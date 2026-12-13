from hashlib import sha256
from pathlib import Path
import unittest
from research.scientific_ivr_generalization_20261213.s2n import guard


def synthetic(deltas):
    return [dict(seed=s,verified=True,budget=429,test_truth_access_count=0,api_requests=0,
                 development={guard.METRIC:1+v,"all_outputs_finite":True},
                 S_metrics={guard.METRIC:1,"all_outputs_finite":True}) for s,v in zip(guard.SEEDS,deltas)]


class GateTest(unittest.TestCase):
    def test_requirement(self):
        rule=Path(__file__).resolve().parents[1]/"FOLLOWUP.md"
        self.assertEqual(sha256(rule.read_bytes()).hexdigest(),guard.FOLLOWUP)
        self.assertEqual(rule.read_bytes(),Path(__file__).with_name("FOLLOWUP.md").read_bytes())

    def test_threshold(self):
        self.assertTrue(guard.decision(synthetic([-.5]*4+[0]))["eligible"])
        self.assertFalse(guard.decision(synthetic([-.5]*3+[0,0]))["eligible"])
        self.assertFalse(guard.decision(synthetic([-.125]*4+[.375]))["eligible"])
        self.assertFalse(guard.decision(synthetic([-.125]*4+[.50]))["eligible"])
        self.assertTrue(guard.decision(synthetic([-.125]*4+[.25]))["eligible"])

    def test_missing_or_duplicated(self):
        values=synthetic([-.2]*5)
        for sample in (values[:-1],values[:-1]+[values[0]],values[::-1]):
            with self.assertRaises(RuntimeError):
                guard.decision(sample)

    def test_no_prefix_or_overshoot(self):
        self.assertEqual([guard.next_budget(b) for b in guard.BUDGETS[3:-1]],
                         [461,493,525,557,589,621,653])
        for b in (333,365,397,653):
            with self.assertRaises(RuntimeError):
                guard.next_budget(b)

    def test_no_cross_state_reuse(self):
        row=dict(active_labels=429,round=3,method="current_ivr",seed=157,reused_stage_a=False,
                 test_truth_access_count=0,labeled_ids_hash="SSN",pool_ids_hash="U",validation={},
                 fit=dict(member=0,checkpoint_sha256="x",train_rows=429,validation_rows=416,
                          test_labels_used_for_fit_or_checkpoint_selection=0))
        sealed=dict(seed=157,labeled_ids_hash="SSN",pool_ids_hash="U",development={},checkpoint_sha256="x")
        guard.check_origin(row,sealed)
        for k,v in (("method","scientific_purellm"),("labeled_ids_hash","SNN"),("pool_ids_hash","U0")):
            with self.assertRaises(RuntimeError):
                guard.check_origin({**row,k:v},sealed)


class EstimandTest(unittest.TestCase):
    def test_first_node(self):
        from .analysis import decompose
        base=[1.0]*11
        new=base.copy()
        new[3]=.75
        result=decompose(new,base)
        self.assertAlmostEqual(result["first_interval"],-.0125)
        self.assertAlmostEqual(result["remaining_intervals"],-.0125)
        self.assertAlmostEqual(result["first_node"],-.025)
        self.assertAlmostEqual(result["later_nodes"],0)
        self.assertAlmostEqual(result["aulc"],-.025)

    def test_endpoint(self):
        from .analysis import decompose
        base=[1.0]*11
        new=base.copy()
        new[-1]=.75
        result=decompose(new,base)
        self.assertAlmostEqual(result["first_interval"],0)
        self.assertAlmostEqual(result["remaining_intervals"],-.0125)
        self.assertAlmostEqual(result["later_nodes"],-.0125)
        self.assertAlmostEqual(result["aulc"],-.0125)

    def test_reject_crossovers_and_missing(self):
        from .analysis import decompose,area
        with self.assertRaises(RuntimeError):
            area([.5]*10)
        with self.assertRaises(RuntimeError):
            decompose([1.0]*11,[.5]*11)


class ObservedTest(unittest.TestCase):
    def test_rejected_by_both_checks(self):
        from .assess import decision
        import json
        folder=Path(__file__).parent
        record=decision()
        remote=json.loads((folder/"gate.json").read_bytes())
        self.assertEqual(record,json.loads((folder/"decision.json").read_bytes()))
        self.assertEqual(record["wins"],2)
        self.assertFalse(record["eligible"])
        self.assertEqual(sum(v>=0 for v in record["delete_one"].values()),3)
        self.assertEqual({k:remote[k] for k in record if k!="source_sha256"},
                         {k:v for k,v in record.items() if k!="source_sha256"})
        expense=json.loads((folder/"cost.json").read_bytes())
        self.assertEqual(expense["new_gradient_banks"]+expense["fits"]+expense["api_requests"],0)
