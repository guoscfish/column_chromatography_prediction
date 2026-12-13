import unittest
import pandas as pd
if __package__:
    from . import analysis as a
else:
    import analysis as a


class TestAnalysis(unittest.TestCase):
    def synthetic(self):
        return pd.DataFrame([dict(seed=s,budget=333,arm=k,error=y,V2_r2=1-y)
                             for s in a.SEEDS for k,y in (("A",.1 if s==157 else .3),("B",.2))])

    def test_sign_and_denominator(self):
        pairs=a.pair(self.synthetic(),[("A","B")],["error","V2_r2"])
        stats=a.stats(pairs)
        self.assertEqual(len(stats),12)
        self.assertTrue(stats[stats.omitted==157].n.eq(4).all())
        self.assertTrue(stats[stats.omitted=="none"].improved.eq(1).all())
        self.assertTrue(stats[stats.omitted==157].improved.eq(0).all())
        for v in stats.worst_degradation:
            self.assertAlmostEqual(v,.1)

    def test_missing_or_duplicate(self):
        df=self.synthetic()
        with self.assertRaises(ValueError):
            a.stats(a.pair(df.iloc[:-2],[("A","B")],["error"]))
        with self.assertRaises(ValueError):
            a.pair(pd.concat([df,df]),[("A","B")],["error"])

    @unittest.skipUnless((a.HERE/"verified.json").exists(),"not sealed yet")
    def test_full_run(self):
        f,d,c=a.load()
        self.assertEqual(len(a.pair(f)),1050)
        self.assertEqual(len(a.stats(a.pair(f))),1260)
        self.assertEqual((len(c),len(d)),(45,45))
        self.assertTrue((c.training_seconds>0).all())
