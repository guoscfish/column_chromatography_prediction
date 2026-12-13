"""No source labels required. Run using Python with NumPy."""
import unittest
import numpy as np

from strata import score, leave_one, dynamic_masks
from summarize import area, components, summarize_pairs, audit, read, AGG


class Stratification(unittest.TestCase):
    def test_square_error_before_equal_weighting(self):
        e = np.array([1.,9.,9.])
        mol = np.array([0,1,1])
        r = score(e,mol,np.ones(3,bool))
        self.assertAlmostEqual(r["row_nrmse"],(19/3)**.5)
        self.assertAlmostEqual(r["macro_nrmse"],5**.5)
        self.assertNotEqual(r["macro_nrmse"],2.)

    def test_outside_empty_is_not_zero(self):
        r = score(np.array([1.]),np.array([0]),np.array([False]))
        self.assertEqual((r["rows"],r["molecules"]),(0,0))
        self.assertIsNone(r["row_nrmse"])
        self.assertIsNone(r["macro_nrmse"])

    def test_components_add_on_same_support(self):
        mol = np.array([0,0,1,2,2])
        left = np.array([1.,1.,5.,4.,1.])
        right = np.array([9.,9.,4.,1.,1.])
        support = np.ones(len(mol),bool)
        a,b = [score(e,mol,support) for e in (left,right)]
        for w in ("row","macro"):
            terms = [components(a,b,score(left,mol,m),score(right,mol,m),w)
                     for m in (mol==0,mol!=0)]
            self.assertAlmostEqual(sum(terms),a[w+"_nrmse"]-b[w+"_nrmse"])
            self.assertLess(terms[0],0)
            self.assertGreater(terms[1],0)

    def test_whole_molecule_leave_out(self):
        mol = np.array([0,0,1,2,2])
        values = np.arange(55,dtype=float).reshape(11,5)
        removed = leave_one(values,mol)
        for j in range(3):
            for i,e in enumerate(values):
                result = score(e,mol,mol!=j)
                for w in ("row","macro"):
                    self.assertAlmostEqual(removed[w][i,j],result[w+"_nrmse"])

    def test_dynamic_four_cells(self):
        strata = dynamic_masks(np.array([0,1,1,1,1],bool),np.array([1,1,1,0,0],bool),np.array([1,1,0,1,0],bool))
        for i,name in enumerate(("both","left","right","neither"),1):
            self.assertEqual(np.flatnonzero(strata[name]).tolist(),[i])

    def test_missing_seed_and_short_window_rejected(self):
        with self.assertRaises(ValueError):
            area([0.]*10)
        with self.assertRaises(ValueError):
            summarize_pairs([dict(seed=157,delta=-.1,arm="S")],["arm"])
        self.assertEqual(area([1.]*11),1.)

    def test_integrity(self):
        c=audit()
        self.assertEqual(c[6101,"S",365,"omit_9"]["rows"],396)
        self.assertEqual(c[6101,"S",365,"omit_9"]["molecules"],177)
        difficulty = {r["group"]:r for r in read(AGG/"difficulty.csv") if r["arm"]=="initial"}
        self.assertEqual(difficulty["fixed_11"]["molecules"],9)
        self.assertAlmostEqual(float(difficulty["fixed_11"]["sse"]),158.902637726879)


if __name__ == "__main__":
    unittest.main()
