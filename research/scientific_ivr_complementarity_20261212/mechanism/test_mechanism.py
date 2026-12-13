"""Synthetic guards for common-state comparisons, no fitting and no labels."""
import unittest
import pandas as pd

from research.scientific_ivr_complementarity_20261212.mechanism.analyze import SEEDS, ERR, windows, summarize


class WindowTest(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([
            dict(seed=seed, strategy=arm, budget=333+32*i, checkpoint_sha256="x"*64 if i==0 else arm*64,
                 **{ERR: score})
            for seed in SEEDS for arm, losses in (("S",[1.0,.2,1.0]), ("N",[1.0,.6,.1]))
            for i, score in enumerate(losses)])
        self.anchors = pd.DataFrame([dict(seed=seed, source_study="shared", label_budget=333,
                                          ordered_L_sha256="l"*64, ordered_U_sha256="u"*64,
                                          checkpoint_sha256="x"*64) for seed in SEEDS])

    def compute(self):
        return pd.DataFrame(windows(self.frame, self.anchors, "shared",333,2))

    def test_choose_whole_window(self):
        frame = self.compute()
        result = frame[(frame.steps==2) & (frame.metric=="normalized_AULC")].iloc[0]
        self.assertAlmostEqual(result.S,.6)
        self.assertAlmostEqual(result.N,.575)
        self.assertAlmostEqual(result.oracle,.575)
        self.assertEqual(result.winner,"N")

    def test_foreign_checkpoint(self):
        self.frame.loc[0, "checkpoint_sha256"]="y"*64
        with self.assertRaisesRegex(ValueError, "unshared"):
            self.compute()

    def test_missing_seed(self):
        self.frame = self.frame[self.frame.seed!=6101]
        with self.assertRaisesRegex(ValueError,"missing seed"):
            self.compute()

    def test_missing_node(self):
        self.frame = self.frame.drop(1)
        with self.assertRaisesRegex(ValueError,"invalid"):
            self.compute()

    def test_loo_rechooses_reference(self):
        frame = pd.DataFrame(dict(seed=SEEDS,S=[.9,.9,.9,.1,.9], N=[.8]*5))
        frame["S_minus_N"]=frame.S-frame.N
        frame["oracle"]=frame[["S","N"]].min(axis=1)
        self.assertEqual(summarize(frame)["best_fixed"], "S")
        self.assertEqual(summarize(frame,6101)["best_fixed"], "N")
        self.assertAlmostEqual(summarize(frame,6101)["mean_headroom"],0.0)
