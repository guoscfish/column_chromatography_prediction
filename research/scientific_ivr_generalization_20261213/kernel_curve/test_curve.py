import unittest
import pandas as pd
if __package__:
    from . import summarize as s
else:
    import summarize as s


class CurveTest(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame([dict(seed=i,arm=a,AULC=.4 if a=="C" else .5) for i in s.SEEDS for a in s.ARMS])

    def test_gate(self):
        f=self.fixture()
        self.assertTrue(s.gate(f)["pass_all"])
        f.loc[(f.seed==157)&(f.arm=="C"),"AULC"]=.5
        self.assertTrue(s.gate(f)["pass_all"])
        f.loc[(f.seed==887)&(f.arm=="C"),"AULC"]=.5
        self.assertFalse(s.gate(f)["pass_all"])
        f=self.fixture()
        f.loc[f.arm=="S","AULC"]=.38
        self.assertFalse(s.gate(f)["pass_all"])
        with self.assertRaises(ValueError):
            s.gate(f.iloc[:-1])

    def test_gate_without_6101(self):
        f=self.fixture()
        f.loc[(f.seed==887)&(f.arm=="C"),"AULC"]=.85
        self.assertFalse(s.gate(f)["pass_all"])
        self.assertEqual(s.gate(f)["improved"],4)
        self.assertLess(s.gate(f)["C_minus_N"],0)

    def test_integral(self):
        f=pd.DataFrame(dict(seed=[157]*4,budget=s.BUDGETS,arm=["S"]*4,seen_nrmse=[.1]*4,
                            unseen_nrmse=[.2]*4,combined_normalized_rmse=[1,1,0,0]))
        self.assertAlmostEqual(s.aulc(f).iloc[0].AULC,.5)
        with self.assertRaises(ValueError):
            s.aulc(f.iloc[:3])

    @unittest.skipUnless((s.HERE/"verified.json").exists(),"no verified curves yet")
    def test_actual(self):
        curves,cost=s.load()
        self.assertEqual(len(cost),20)
        self.assertFalse(s.gate(s.aulc(curves))["auto_extend"])
