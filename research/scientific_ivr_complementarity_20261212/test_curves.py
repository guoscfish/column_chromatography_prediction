import unittest
import numpy as np
from curves import GRID, first, area, HERE, load, SEEDS


class TestComparison(unittest.TestCase):
    def test_normalization(self):
        self.assertAlmostEqual(area(GRID,np.linspace(.8,.4,11)),.6)
        self.assertAlmostEqual(area(GRID,np.full(11,.3)),.3)

    def test_gap(self):
        with self.assertRaises(AssertionError):
            area(GRID[:-1],np.full(10,.5))

    def test_first_not_last(self):
        self.assertEqual(first(np.array([.8,.51,.6,.3]),.51),365)
        self.assertIsNone(first(np.array([.8,.7]),.5))

    def test_correspondence(self):
        old=load(HERE/'evidence/archives.json')
        for s in SEEDS:
            rows=old[str(s)]
            self.assertEqual(rows['S3N'][:4],rows['S'][:4])
            self.assertEqual(rows['S6N'][:7],rows['S'][:7])
            self.assertEqual(3,len({rows[k][5]['checkpoint_sha256'] for k in ['S','N','S3N']}))
            self.assertIn('a_recovery_2357',old['2357']['S6N'][7]['source'])

    def test_decisions(self):
        old=load(HERE/'evidence/archives.json')
        for seed in SEEDS:
            for b in (333,429,525):
                d=load(HERE/f'revision_audit/L{b}/seed_{seed}/decision.json')
                state=old[str(seed)]['S'][(b-333)//32]
                self.assertEqual(d['source']['ordered_L_sha256'],state['labeled_ids_hash'])
                self.assertEqual(d['source']['ordered_U_sha256'],state['pool_ids_hash'])
                self.assertEqual(d['source']['start_checkpoint_sha256'],state['checkpoint_sha256'])


if __name__=='__main__':
    unittest.main()
