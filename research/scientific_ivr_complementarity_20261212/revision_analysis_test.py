"""Run with standard Python, independent of the CUDA and plotting stack."""
from copy import deepcopy
import unittest

from revision_analysis import BASE, SEEDS, STAGES, matched_state, read, stage_difference, summarize


class RevisionReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = read(BASE / "evidence" / "archives.json")
        cls.data = {(b,s):matched_state(s,b,cls.archive[str(s)]) for b in STAGES for s in SEEDS}

    def test_other_trajectory_rejected(self):
        for budget, path in [(429,"S3N"), (525,"S6N")]:
            snapshot = deepcopy(self.archive["157"])
            snapshot[path] = snapshot["N"]
            with self.assertRaises(ValueError):
                matched_state(157, budget, snapshot)

    def test_333_pair_sign_and_wins(self):
        block = [self.data[333,s] for s in SEEDS]
        self.assertEqual(sum(row["D_beats_both"] for row in block), 2)
        self.assertEqual(sum(row["D_beats_S"] for row in block), 3)
        self.assertTrue(all(row["swaps"] == 8 for row in block))
        for row in block:
            self.assertAlmostEqual(row["D_real_gain"] - row["S_real_gain"], -row["D_minus_S"])

    def test_missing_d_is_never_imputed(self):
        tmp = deepcopy(self.data)
        for seed in SEEDS:
            tmp[429,seed]["D_minus_S"] = -.01 if seed == 157 else None
        changes = stage_difference(tmp)
        self.assertEqual(len(changes),15)
        rows = summarize(list(tmp.values()),changes)
        group = [row for row in rows if row["start"] == 333 and row.get("later") == 429
                 and row["metric"]=="D_minus_S"]
        overall, omitted = group[:2]
        self.assertEqual((overall["planned_n"],overall["n"]),(5,1))
        self.assertAlmostEqual(overall["mean"], -.01-tmp[333,157]["D_minus_S"])
        self.assertEqual((omitted["omit_seed"],omitted["n"]),(157,0))
        self.assertIsNone(omitted["mean"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
