"""Offline tests of contrast direction, missing pairs and provenance."""
import csv
from pathlib import Path
import unittest
from unittest.mock import patch

import summarize as analysis


class SolRevisionTests(unittest.TestCase):
    def test_interaction_is_not_an_endpoint_contrast(self):
        # D(Sol) still loses to D(S), but its gain is larger.
        d = analysis.paired(dict(DSol=.6, DS=.5, Sol=.8, S=.55, N=.58))
        self.assertAlmostEqual(d["DSol_minus_DS"], .10)
        self.assertAlmostEqual(d["DSol_minus_N"], .02)
        self.assertAlmostEqual(d["interaction"], -.15)

    def test_missing_arm_has_no_imputed_gain(self):
        rows = []
        for n in analysis.SEEDS:
            d = analysis.paired(dict(DSol=None if n==157 else .6, DS=.5, Sol=.8, S=.55, N=.58))
            rows.append(dict(seed=n, **d))
        stats = {(x["contrast"],x["omitted_seed"]):x for x in analysis.summary(rows)}
        self.assertEqual(stats["interaction",None]["planned"], 5)
        self.assertEqual(stats["interaction",None]["n"], 4)
        self.assertEqual(stats["interaction",887]["n"], 3)
        self.assertEqual(stats["interaction",157]["n"], 4)
        self.assertEqual(stats["DS_minus_S",None]["n"], 5)
        self.assertEqual(stats["DSol_minus_N",None]["improved"], 0)
        self.assertEqual(stats["interaction",None]["worst_degradation"], 0)

    def test_reject_misaligned_bank_decision_or_swaps(self):
        old = analysis.read(analysis.OLD / "evidence/archives.json")
        lock = analysis.read(analysis.HERE / "inputs.json")
        def index(name):
            with (analysis.SOL / "first_round" / f"{name}.csv").open() as f:
                return {(int(r["seed"]),r["arm"]):r for r in csv.DictReader(f)}
        original = analysis.read
        for key in ("bank_sha256","start_checkpoint_sha256","accepted_sha256","swaps"):
            def modified(path):
                data = original(path)
                if Path(path).name == "seed_157_decision.json":
                    if key == "swaps":
                        data[key] = 9
                    else:
                        data["source"][key] = "wrong"
                return data
            with patch.object(analysis, "read", modified), self.assertRaisesRegex(ValueError, "source mismatch"):
                analysis.local(157, old["157"], lock, index("bindings"), index("batches"))


if __name__ == "__main__":
    unittest.main()
