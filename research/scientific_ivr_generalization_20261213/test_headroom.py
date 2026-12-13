import unittest
from opportunity import compute,SEEDS,STAGES


class Tests(unittest.TestCase):
    def setUp(self):
        self.pairs={(s,t):dict(S=.75,N=.5) for s in SEEDS for t in STAGES}

    def test_fixed_optimum(self):
        rows,_=compute(self.pairs)
        self.assertEqual(rows[5]['room_after_stage_best'],0)
        self.assertEqual(rows[5]['room_over_fixed'],0)
        self.assertAlmostEqual(rows[5]['room_after429'],.15)

    def test_outlier(self):
        self.pairs[6101,397]=dict(S=.1,N=.6)
        rows,detail=compute(self.pairs)
        self.assertAlmostEqual(rows[2]['room_after_stage_best'],.1)
        self.assertAlmostEqual(rows[5]['room_after_stage_best'],.02)
        self.assertEqual(next(x for x in rows if x['omit']==6101 and x['stage']==397)['room_after_stage_best'],0)
        self.assertEqual(len(detail),30)

    def test_tie(self):
        for p in self.pairs.values():p['N']=p['S']
        rows,_=compute(self.pairs)
        self.assertTrue(all(r['room_after429']==0 for r in rows))

    def test_missing(self):
        self.pairs.pop((6101,397))
        with self.assertRaises(ValueError):compute(self.pairs)
