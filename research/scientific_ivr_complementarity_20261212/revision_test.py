"""CPU-only tests in the frozen deployment, with optional read-only GPFS replay."""
import os
import unittest
from pathlib import Path

import numpy as np

from .revision_replay import (SEEDS, ROUNDS, choose_d, read, paths, validate_decision,
                              build_dependencies, orig, qualify, apply_changes)


class Objective:
    def __init__(self, weights):
        self.weights = weights
        self.positions = dict.fromkeys(range(64))

    def __call__(self, batch):
        return sum(self.weights[i] for i in batch)


class RevisionTest(unittest.TestCase):
    def test_no_change(self):
        result = choose_d(Objective([1]*64), range(32), range(32,64), {})
        self.assertTrue(result["no_swap"])
        self.assertEqual(result["batch"], list(range(32)))

    def test_swap_limit_without_retention_threshold(self):
        result = choose_d(Objective([0]*32+[1]*32), range(32), range(32,64), {})
        self.assertEqual(result["batch"], list(range(32,40))+list(range(8,32)))
        self.assertEqual(result["actual_swaps"], 8)
        self.assertEqual(result["gain_after"], 8)

    def test_dependency_closure(self):
        notes = [{"position": i, "required_peers": []} for i in range(32)]
        notes[1]["required_peers"] = [0, 55]
        deps = build_dependencies(range(32), notes)
        self.assertEqual(deps, {1: (0,)})
        with self.assertRaises(ValueError):
            apply_changes(range(32), [(0, 32)], range(64), deps)
        with self.assertRaises(ValueError):
            build_dependencies(range(32), notes[:-1])
        result = choose_d(Objective([0, 1]+[100]*30+[5]*32), range(32), range(32,64), deps)
        self.assertEqual(result["batch"], [32, 33]+list(range(2,32)))
        self.assertEqual(result["changes"][0]["group_size"], 2)

    def test_invalid_decision(self):
        for changes in ([(0,32)]*2, [(1,64)], [(i,32+i) for i in range(9)]):
            with self.assertRaises(ValueError):
                apply_changes(range(32), changes, range(64), {})
        with self.assertRaises(RuntimeError):
            validate_decision(dict(batch=list(reversed(range(32))), changes=[], no_swap=True,
                                   required_peers={}, science_batch=list(range(32)),
                                   ivr_batch=list(range(32,64)), actual_swaps=0))

    def test_source_forks(self):
        self.assertEqual(paths(Path("."), 2357, 429).stage.name, "a")
        self.assertEqual(paths(Path("."), 2357, 525).stage.name, "a_recovery_2357")
        self.assertEqual(paths(Path("."), 157, 525).stage.name, "a")
        self.assertIn("counterfactual_s_origin", paths(Path("."), 157, 429).numeric.parts)
        with self.assertRaises(KeyError):
            paths(Path("."), 157, 493)

    @unittest.skipUnless(os.environ.get("REVISION_GPFS_AUDIT") == "1", "requires original GPFS")
    def test_ivr_replay(self):
        """Re-run the unmodified acquisition for all 15 fixed banks, without a model."""
        for b in ROUNDS:
            for seed in SEEDS:
                with self.subTest(budget=b, seed=seed):
                    p = paths(Path(os.environ["GPFS"]), seed, b)
                    state, _, _, nsel = qualify(p)
                    d = read(p.audit / "decision.json")
                    validate_decision(d)
                    self.assertEqual(state.context.ids(state.pool[d["batch"]]), d["batch_ids"])
                    bank = np.load(p.numeric / "acquisition_artifacts/gradient_bank.npy", allow_pickle=False)
                    result = orig.select_gradient_ivr(bank, state.labeled, state.pool)
                    self.assertEqual(list(result["selected_candidate_positions"]), d["ivr_batch"])
                    self.assertEqual(state.context.ids(result["selected_canonical_indices"]), nsel["outgoing_ids"])
                    gain = result["audit"]["initial_risk"] - result["audit"]["final_risk"]
                    self.assertAlmostEqual(gain, d["ivr_gain"], delta=1e-10)
                    print("N replay PASS", seed, b, abs(gain-d["ivr_gain"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
