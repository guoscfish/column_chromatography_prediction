"""Prefix, ordered support and cap regressions independent of the optional CUDA stack."""

import hashlib
import json
from pathlib import Path
import unittest

from research.scientific_ivr_complementarity_20261212 import switch_guard as guard


class SwitchTest(unittest.TestCase):
    def setUp(self):
        self.finish = {"contract": dict(seed=157, origin_strategy="S", executed_strategy="N",
                        budgets=[429, 461, 493], experiment_lane="historical-development",
                        api_requests=0, test_truth_access_count=0),
                       "curve": [dict(budget=b) for b in (429, 461, 493)]}
        self.source = dict(seed=157, round=5, active_labels=493, method="current_ivr", test_truth_access_count=0,
                           fit=dict(checkpoint_sha256="sn", checkpoint_state_hash="state"),
                           labeled_ids_hash="l", pool_ids_hash="u")
        self.acq = dict(method="current_ivr", source_round=5, outer_seed=157, source_checkpoint_sha256="sn",
                        source_checkpoint_state_hash="state", ordered_labeled_ids_hash="l", ordered_pool_ids_hash="u",
                        ordered_reference_ids_hash="u", audit=dict(reference="current_u",
                        reference_previously_acquired_rows=0, labeled_rows=493, reference_rows=2837,
                        factor_dimension=512, noise_covariance=[[1, 0], [0, 1]], target_loss=[[0.5, 0], [0, 0.5]]))
        self.choice = dict(outgoing_ids=list(range(32)), acquisition_contract=self.acq)

    def test_prefix_and_cap(self):
        guard.check_prefix(157, guard.SHORT_SHA256[157], self.finish)
        self.assertEqual(guard.BUDGETS[guard.START+1:guard.END+1], (525, 557, 589, 621, 653))
        self.assertEqual((guard.END-guard.START)*len(guard.SHORT_SHA256), 25)

    def test_actual_frozen_prefixes(self):
        study = Path(__file__).resolve().parent
        archive = study.parent / "lmabo_adaptive_acquisition_20261209" / "evidence"
        frozen = json.loads((archive / "s_origin_run_receipts_20261211.json").read_bytes())
        self.assertEqual({r["contract"]["seed"] for r in frozen}, set(guard.SHORT_SHA256))
        for receipt in frozen:
            seed = receipt["contract"]["seed"]
            wire = json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n"
            guard.check_prefix(seed, hashlib.sha256(wire.encode()).hexdigest(), receipt)
            audit = json.loads((study / "evidence/switch_audit" / f"seed_{seed}.json").read_bytes())
            self.assertEqual(audit["short_complete_sha256"], guard.SHORT_SHA256[seed])
            for node, expected in zip(audit["nodes"], receipt["curve"]):
                for key in ("budget", "fit_receipt_sha256", "checkpoint_sha256"):
                    self.assertEqual(node[key], expected[key])

    def test_five_real_l493_states_are_distinct(self):
        archive = Path(__file__).resolve().parent / "evidence/archives.json"
        states = json.loads(archive.read_bytes())
        for seed in guard.SHORT_SHA256:
            rows = [states[str(seed)][arm][5] for arm in ("S", "N", "S3N")]
            self.assertTrue(all(row["budget"] == 493 for row in rows))
            for key in ("checkpoint_sha256", "labeled_ids_hash", "pool_ids_hash", "fit_receipt_sha256"):
                self.assertEqual(len({row[key] for row in rows}), 3)
            self.assertEqual(len({row["dev_sha256"] for row in rows}), 1)
            self.assertEqual(len({row["init_sha256"] for row in rows}), 1)

    def test_spliced_prefix_and_wrong_seed(self):
        for digest in ("pure-S", "pure-N", guard.SHORT_SHA256[887]):
            with self.assertRaises(RuntimeError):
                guard.check_prefix(157, digest, self.finish)
        self.finish["curve"][2]["budget"] = 525
        with self.assertRaises(RuntimeError):
            guard.check_prefix(157, guard.SHORT_SHA256[157], self.finish)

    def test_wrong_origin_or_label_access(self):
        for key, value in (("origin_strategy", "N"), ("executed_strategy", "S"), ("test_truth_access_count", 1)):
            record = {**self.finish, "contract": {**self.finish["contract"], key: value}}
            with self.assertRaises(RuntimeError):
                guard.check_prefix(157, guard.SHORT_SHA256[157], record)

    def test_support_checkpoint_and_reference(self):
        guard.check_step(self.source, self.choice, self.acq)
        for key in ("ordered_labeled_ids_hash", "ordered_pool_ids_hash", "ordered_reference_ids_hash",
                    "source_checkpoint_sha256", "source_checkpoint_state_hash", "outer_seed", "source_round"):
            acq = {**self.acq, key: "other"}
            with self.assertRaises(RuntimeError):
                guard.check_step(self.source, {**self.choice, "acquisition_contract": acq}, acq)
        self.acq["audit"]["reference"] = "fixed_u0"
        with self.assertRaises(RuntimeError):
            guard.check_step(self.source, self.choice, self.acq)

    def test_duplicate_batch_and_late_step(self):
        self.choice["outgoing_ids"][31] = 30
        with self.assertRaises(RuntimeError):
            guard.check_step(self.source, self.choice, self.acq)
        self.source["round"] = 10
        with self.assertRaises(RuntimeError):
            guard.check_step(self.source, self.choice, self.acq)

    def test_disjoint(self):
        guard.isolated("/runs/independent", "/runs/archived")
        for path in ("/runs", "/runs/archived", "/runs/archived/resources"):
            with self.assertRaises(RuntimeError):
                guard.isolated(path, "/runs/archived")


if __name__ == "__main__":
    unittest.main()
