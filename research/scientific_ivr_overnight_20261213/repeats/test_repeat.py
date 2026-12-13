import unittest

import pandas as pd

from research.scientific_ivr_overnight_20261213.repeats import analyze as a


class RepeatTests(unittest.TestCase):
    def setUp(self):
        self.control=a.load(a.HERE,partial=True).query("kind!='new'").copy()

    def test_control_fingerprint(self):
        self.assertEqual(len(self.control),59)
        a.validate(self.control,partial=True)
        self.assertEqual(len(a.paired(self.control)),50)

    def test_missing_arms_are_not_averaged(self):
        paired=a.paired(self.control)
        self.assertEqual(set(paired.member),{0})
        self.assertEqual(set(a.average(paired).members),{"original"})

    def test_foreign_order(self):
        df=self.control
        df.loc[df.kind=="task_e","L"]="wrong"
        with self.assertRaisesRegex(ValueError,"cross-trajectory"):
            a.validate(df,partial=True)

    def test_changed_training_seed(self):
        df=self.control
        df.loc[df.kind=="task_e","training_seed"]=0
        with self.assertRaisesRegex(ValueError,"RNG"):
            a.validate(df,partial=True)

    def test_wrong_checkpoint(self):
        df=self.control
        df.loc[(df.target==461)&(df.arm=="D")&(df.seed==6101),"origin_ckpt"]="other"
        with self.assertRaisesRegex(ValueError,"foreign origin"):
            a.validate(df,partial=True)

    def test_disallowed_access(self):
        for field in ("test_truth_access_count","unlabeled_truth_count","api_calls","gradient_banks"):
            df=self.control.copy()
            df.loc[df.index[0],field]=1
            with self.assertRaisesRegex(ValueError,"invalid data access"):
                a.validate(df,partial=True)

    @unittest.skipUnless((a.HERE/"receipts/complete.json").exists(),"no final receipt")
    def test_completed_run(self):
        df=a.load(a.HERE)
        a.validate(df)
        paired=a.paired(df)
        self.assertEqual(len(paired),150)
        self.assertEqual(len(a.winners(df)),45)
        summaries=a.summarize(a.average(paired))
        self.assertEqual(len(summaries),180)
        self.assertEqual(set(summaries[summaries.omitted!="none"].n_seed),{4})
        total=a.resource_ledger(a.HERE,df).iloc[-1]
        self.assertEqual(total.new_fits,106)
        self.assertEqual(total.cache_rechecks,4)
        self.assertGreater(total.workflow_wall_seconds,total.training_seconds)

    def test_paired_sign_and_seed_denominator(self):
        controls=a.paired(self.control).query("target==365 and contrast=='S-N'")
        repeated=pd.concat([controls.assign(member=m,delta=-controls.delta if m==1 else controls.delta)
                            for m in range(3)])
        by_seed=a.average(repeated)
        all_rows=by_seed[by_seed.members=="all"]
        self.assertTrue((all_rows.flips_vs_member0==1).all())
        summary=a.summarize(by_seed)
        self.assertEqual(len(summary),18)
        self.assertTrue((summary[summary.omitted=="none"].n_seed==5).all())
