import csv
from pathlib import Path
import unittest

from research.scientific_ivr_overnight_20261213.coverage import design


class TestDesign(unittest.TestCase):
    def setUp(self):
        self.molecules = [i % 16 for i in range(128)]
        self.conditions = [i // 16 for i in range(128)]
        self.batches = [list(range(32)), list(range(32,64))]

    def choose(self, gain):
        return design.choose(self.batches[0], self.batches, self.molecules, self.conditions, gain)

    def test_same_slots_distinct_conditions_and_tie(self):
        batch, trace = self.choose(lambda chosen: len(chosen))
        self.assertEqual(batch, list(range(64, 96)))
        self.assertEqual(len(trace),32)
        self.assertTrue(all(t["marginal"]==1 for t in trace))

    def test_uses_global_objective_without_changing_slot_order(self):
        batch, trace = self.choose(sum)
        self.assertEqual([t["position"] for t in trace], list(reversed(range(96,128))))
        self.assertEqual(batch, list(range(112,128))+list(range(96,112)))
        self.assertEqual(sum(batch), trace[-1]["gain"])

    def test_duplicate_inputs_do_not_fill_slots(self):
        self.conditions[64:] = [4]*64
        with self.assertRaisesRegex(ValueError, "insufficient"):
            self.choose(sum)

    def test_union_input_exclusion(self):
        self.conditions[64:96] = [3]*32
        batch, _ = self.choose(lambda x: len(x))
        self.assertEqual(set(batch), set(range(96,128)))

    def test_invalid_score(self):
        with self.assertRaisesRegex(ValueError, "scores"):
            self.choose(lambda x: float("nan"))

    def test_slot_order_does_not_change_selection(self):
        batch, trace = self.choose(sum)
        self.batches[0].reverse()
        other, other_trace = self.choose(sum)
        self.assertEqual(set(batch), set(other))
        self.assertEqual(trace, other_trace)
        self.assertEqual([self.molecules[i] for i in other], [self.molecules[i] for i in self.batches[0]])

    def test_real_replays(self):
        with Path(__file__).with_name("replay.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows),10)
        self.assertEqual({(int(r["seed"]),r["arm"]) for r in rows},
                         {(seed,arm) for seed in (157,887,2357,6101,12203) for arm in ("S","N")})
        for row in rows:
            self.assertEqual(int(row["row_changes"]),32)
            self.assertEqual(int(row["distinct_inputs"]),32)
            self.assertLess(float(row["gain_replay_error"]),1e-9)
        self.assertEqual(len({row["decision_sha256"] for row in rows}),10)


if __name__ == "__main__":
    unittest.main()
