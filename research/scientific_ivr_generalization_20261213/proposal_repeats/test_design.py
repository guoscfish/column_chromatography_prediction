"""Offline tests. Synthetic score/metric examples, no model or data-source access."""
from copy import deepcopy
import unittest
from analysis import dispersion,evaluate,manifest,summary,VIEWS
from rules import (ARMS,BRIDGE,ERR,FIXED,GPU,OLD,SEEDS,controls,member0_check,recovery,
                   score_check,validate_row)


class Qualification(unittest.TestCase):
    def setUp(self):
        self.lock=manifest()
        self.refs=controls(OLD/"receipts",157)
        self.control=self.refs["S",0]
        meta=dict(accepted=True,repair=False,replies=["reply"],historical_hit=False,validation_sha256="proof",
                  primary_sha256="request",batch_sha256="batch",target_labeled_sha256="l")
        self.s=dict(seed=157,source_sha256=self.lock["pair"]["worker/score.py"],
                    contract_sha256=self.lock["pair"]["PROTOCOL.md"],
                    history_sha256=self.lock["pair"]["worker/prior.json"],
                    test_truth_access_count=0,new_gradient_banks=0,
                    checkpoint=self.control["origin_ckpt"],labeled=self.control["previous_L"],pool=self.control["previous_U"],
                    arms=dict(a=meta,b=dict(meta,batch_sha256="other")),statuses=dict(a="ACCEPTED",b="ACCEPTED"),
                    gains=dict(a=1.,b=1.,S=1.,N=2.,prior_sol=1.),selected="a",
                    score_replay_error={k:1e-15 for k in ("a","b","S","N","prior_sol")})
        self.r=dict(seed=157,draw="a",round=1,budget=365,score_sha256="digest",source_checkpoint_sha256=self.s["checkpoint"],
                    ordered_batch_sha256="batch",labeled_ids_hash="l",accepted_sha256="proof",
                    accepted_after_repair=False,primary_request_sha256="request",accepted_reply_sha256="reply",
                    model="gpt-6.2-sol",effort="max",test_truth_access_count=0,new_gradient_banks=0,new_fits=1,
                    physical_gpu_uuid=GPU[1],bridge_sha256=BRIDGE[1],development=self.control)

    def test_historical_member_alignment(self):
        for s in SEEDS:
            refs=controls(OLD/"receipts",s)
            self.assertEqual(len(refs),6)
            for m in range(3):
                self.assertEqual(refs["S",m]["initialization_hash"],refs["N",m]["initialization_hash"])

    def test_tie_fixed_before_training(self):
        self.assertEqual(score_check(157,self.s,self.lock,self.control),list(ARMS))
        with self.assertRaises(ValueError):
            score_check(157,dict(self.s,selected="b"),self.lock,self.control)

    def test_reject_foreign_support_and_bad_replay(self):
        for change in (dict(pool="different"),dict(seed=887),dict(new_gradient_banks=1),
                       dict(score_replay_error=dict(self.s["score_replay_error"],b=.2))):
            with self.assertRaises(ValueError):
                score_check(157,dict(self.s,**change),self.lock,self.control)

    def test_single_verified_arm(self):
        s=deepcopy(self.s)
        s["arms"]["a"]=dict(accepted=False)
        s["statuses"]["a"]="SCIENTIFIC_REJECTED"
        del s["gains"]["a"]
        s["selected"]=None
        self.assertEqual(score_check(157,s,self.lock,self.control),["b"])
        with self.assertRaises(ValueError):
            member0_check(157,"a",self.r,s,"digest")

    def test_receipt_must_bind_order_and_model(self):
        self.assertEqual(member0_check(157,"a",self.r,self.s,"digest"),"a")
        for change in (dict(draw="b"),dict(effort="high"),dict(ordered_batch_sha256="other"),
                       dict(test_truth_access_count=1),dict(score_sha256="different"),dict(new_fits=0)):
            with self.assertRaises(ValueError):
                member0_check(157,"a",dict(self.r,**change),self.s,"digest")

    def test_alias_never_double_charged(self):
        s=deepcopy(self.s)
        s["arms"]["b"]=s["arms"]["a"]
        b=dict(self.r,draw="b")
        with self.assertRaises(ValueError):
            member0_check(157,"b",b,s,"digest")
        self.assertEqual(member0_check(157,"b",dict(b,new_fits=0,reuse_from="a"),s,"digest"),"a")

    def test_reject_unpaired_training_rng(self):
        r=self.refs["S",1]
        for bad in (dict(training_seed=42),dict(initialization_hash="other"),dict(member=2)):
            with self.assertRaises(ValueError):
                validate_row(dict(r,**bad),157,"S",1,self.refs["N",1])

    def test_partial_or_unbound_fit_never_retried(self):
        self.assertEqual(recovery(False,False,"unstarted"),"new")
        self.assertEqual(recovery(True,False,"complete"),"verify")
        self.assertEqual(recovery(True,True,"complete"),"verify")
        for evidence in ((True,False,"partial"),(False,False,"partial"),(False,True,"complete"),
                         (True,False,"unstarted"),(False,False,"complete")):
            with self.assertRaises(ValueError):
                recovery(*evidence)


class Comparisons(unittest.TestCase):
    def setUp(self):
        self.data={(k,m):x for k,xs in {"a":[.3,.5,.4],"b":[.5,.4,.6],"N":[.6,.4,.5],"S":[.5,.4,.3]}.items()
                   for m,x in enumerate(xs)}

    def test_choose_from_mean_not_best_member(self):
        p=evaluate(self.data,"a",(0,1,2))
        self.assertAlmostEqual(p["chosen"],.4)
        self.assertAlmostEqual(p["equal"],.45)
        self.assertAlmostEqual(p["oracle"],.4)
        self.assertAlmostEqual(p["member_oracle"],1.1/3)
        self.assertAlmostEqual(p["chosen_minus_equal"],-.05)
        self.assertAlmostEqual(p["chosen_minus_N"],-.1)
        self.assertAlmostEqual(p["chosen_minus_S"],0)
        self.assertGreater(p["oracle_gap"],0)

    def test_missing_retained_no_swap_in(self):
        del self.data["a",1]
        p=evaluate(self.data,"b",(0,1,2))
        self.assertFalse(p["paired"])
        self.assertIsNone(p["chosen_minus_equal"])
        self.assertIsNone(p["chosen"])
        self.assertIsNotNone(p["b_minus_N"])
        self.assertFalse(dispersion(157,self.data)["complete"])
        self.assertTrue(evaluate(self.data,"b",(0,))["paired"])

    def test_dispersion_and_flips(self):
        q=dispersion(887,self.data)
        self.assertEqual(q["flips_vs_original"],1)
        self.assertTrue(q["both_signs"])
        self.assertAlmostEqual(q["ss_draw"]+q["ss_member"]+q["ss_interaction"],q["ss_total"])
        self.assertAlmostEqual(q["draw_gap"],.1)
        self.assertAlmostEqual(q["pooled_training_sd"],.1)

    def test_seed_vote_and_denominator(self):
        rows=[dict(view=v,seed=s,**evaluate(self.data if s!=157 else {},"a",ms))
              for s in SEEDS for v,ms in VIEWS.items()]
        d={(r["view"],r["contrast"],r["omit"]):r for r in summary(rows)}
        self.assertEqual(d["three","chosen_minus_equal",None]["n"],4)
        self.assertEqual(d["three","chosen_minus_equal",None]["planned"],5)
        self.assertEqual(d["three","chosen_minus_equal",887]["n"],3)
        self.assertEqual(d["three","chosen_minus_equal",157]["n"],4)


if __name__=="__main__":
    unittest.main()
