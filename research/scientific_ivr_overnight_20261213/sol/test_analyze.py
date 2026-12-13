"""CPU-only tests of denominators, aggregation and wrong-prefix safeguards."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import importlib.util

spec = importlib.util.spec_from_file_location("sol_analysis",Path(__file__).with_name("analyze.py"))
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


class ReportTests(unittest.TestCase):
    def setUp(self):
        with TemporaryDirectory() as empty:
            self.rows = a.load_data(Path(empty))

    def test_gap(self):
        self.assertIsNone(a.area([.7,.6,None,.4]))
        self.assertAlmostEqual(a.area([1.,.6,.4]),.65)
        self.assertEqual(len(self.rows),165)
        self.assertEqual(a.gate(self.rows)["status"],"INCOMPLETE")
        for item in a.summarize(a.paired(self.rows)):
            self.assertEqual(item["n"],0)
            self.assertEqual(item["planned_n"],4 if item["omit_seed"] else 5)

    def test_threshold(self):
        base = a.gate(self.rows)
        self.assertAlmostEqual(base["mean"]["Astra"],.6232809747383201)
        self.assertAlmostEqual(base["mean"]["N"],.6468088795832441)
        self.assertAlmostEqual(base["astra_limit"],.6357465942330865)
        for seed in a.SEEDS:
            self.rows[seed,429,"Sol"][a.AULC] = .63
        self.assertEqual(a.gate(self.rows)["status"],"PASS")
        self.rows[6101,429,"Sol"][a.AULC] = .675
        gated = a.gate(self.rows)
        self.assertEqual(gated["status"],"FAIL")
        self.assertTrue(gated["sol_le_n"])
        self.assertFalse(gated["sol_le_astra_x_1p02"])
        self.rows[6101,429,"Sol"][a.AULC] = None
        self.assertEqual(a.gate(self.rows)["status"],"INCOMPLETE")
        summaries = a.summarize(a.paired(self.rows))
        no6101 = [s for s in summaries if s["end"]==429 and s["reference"]=="N"
                  and s["metric"]==a.AULC and s["omit_seed"]==6101]
        self.assertEqual(len(no6101),1)
        self.assertTrue(no6101[0]["complete"])
        self.assertEqual(no6101[0]["n"],4)

    def test_unrelated_checkpoint_rejected(self):
        wrong = dict(seed=157,round=1,budget=365,model="gpt-6.2-sol",effort="max",
                     source_checkpoint_sha256="0"*64,test_truth_access_count=0,
                     physical_gpu_uuid=a.BRIDGE,new_gradient_banks=0,new_fits=1)
        with self.assertRaisesRegex(ValueError,"unbound Sol state"):
            a.check_sol(wrong,157,1,self.rows[157,333,"Sol"])

    def test_r2_sign(self):
        for seed in a.SEEDS:
            for metric in ("V1_r2","V1_rmse"):
                self.rows[seed,365,"Sol"][metric] = self.rows[seed,365,"N"][metric]+.01
        selected = {r["metric"]:r for r in a.summarize(a.paired(self.rows))
                    if r["end"]==365 and r["reference"]=="N" and r["omit_seed"] is None}
        self.assertEqual(selected["V1_r2"]["wins"],5)
        self.assertEqual(selected["V1_rmse"]["losses"],5)
        self.assertAlmostEqual(selected["V1_rmse"]["worst_degradation"],.01)


if __name__=="__main__":
    unittest.main(verbosity=2)
