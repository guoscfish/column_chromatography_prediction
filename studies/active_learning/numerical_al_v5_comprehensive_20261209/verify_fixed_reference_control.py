"""Check C1 refit evidence before considering reuse of the archived C2 control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127.states import load_model
from studies.active_learning.numerical_al_v3_long_horizon_20261129.admission import formal_partition
from studies.active_learning.numerical_al_v3_long_horizon_20261129.phase_integrity import (
    audit_phase, checked_array, verify_transition,
)
from studies.active_learning.numerical_al_v3_long_horizon_20261129.run_v3 import verify_files

from .run_fixed_reference import METHODS, SEEDS, WINDOWS, budget_round


def read(path):
    return json.loads(path.read_text())


def verify(v3, authorization, late, expected_uuid, *, hardware_parity_sha256=None, stage_a_sha256=None):
    contract = read(late / "contract.json")
    terminal = read(late / "complete.json")
    if (contract["mode"] != "late" or tuple(contract["window"]) != WINDOWS["late"]
            or tuple(contract["methods"]) != METHODS or tuple(contract["seeds"]) != SEEDS
            or tuple(terminal["seeds"]) != SEEDS or terminal["test_truth_access_count"] != 0
            or contract["test_truth_access_count"] != 0 or terminal["completed_points"] != 40
            or sha256_file(late / "per_round.csv") != terminal["per_round_sha256"]
            or contract["qualification"]["gpu_uuid"] != expected_uuid
            or (hardware_parity_sha256 is not None
                and contract["qualification"]["hardware_parity_sha256"] != hardware_parity_sha256)
            or (stage_a_sha256 is not None and contract["stage_a_sha256"] != stage_a_sha256)):
        raise RuntimeError("Only a sealed, five-seed C1 run on the target physical GPU can qualify the archived control")

    lineage = audit_phase(v3, 1485, extension_authorization=authorization)
    if contract["V3_completion_sha256"] != lineage["completion_sha256"]:
        raise RuntimeError("The C1 job and C2 historical comparison refer to different V3 archives")
    first, last = map(budget_round, WINDOWS["late"])
    rounds, seed_completion = [], {}
    for seed in SEEDS:
        path = late / f"seed_{seed}" / "complete.json"
        complete = read(path)
        seed_completion[str(seed)] = sha256_file(path)
        arm = late / "rounds" / f"seed_{seed}" / "current_ivr"
        archive = v3 / "rounds" / f"gradient_ivr32-{seed}"
        metrics = [row for row in complete["per_round_metrics"] if row["method"] == "current_ivr"]
        if (complete["seed"] != seed or complete["mode"] != "late" or complete["test_truth_access_count"] != 0
                or len(complete["pair_seals_sha256"]) != last - first
                or [row["budget"] for row in metrics] != list(range(1229, 1326, 32))):
            raise RuntimeError(f"The C1 Current-U replay is incomplete for seed {seed}")
        split = formal_partition(seed)
        ids = split.sample_id.astype(str).to_numpy()
        for index in range(first, last + 1):
            rel = Path(f"round_{index:02d}")
            source, replay = archive / rel, arm / rel
            source_fit, replay_fit = read(source / "fit_receipt.json"), read(replay / "fit_receipt.json")
            budget = 333 + 32 * index
            current = metrics[index - first]
            fit_sha = sha256_file(replay / "fit_receipt.json")
            labeled = checked_array(replay, replay_fit, "labeled_indices")
            pool = checked_array(replay, replay_fit, "unlabeled_indices")
            validation = checked_array(replay, replay_fit, "validation_indices")
            identity = {"method": "current_ivr", "seed": seed, "round": index, "active_labels": budget,
                        "test_truth_access_count": 0}
            if (current["fit_sha256"] != fit_sha
                    or replay_fit["test_truth_access_count"] != 0 or source_fit["test_truth_access_count"] != 0
                    or any(replay_fit.get(key) != value for key, value in identity.items())
                    or current["seed"] != seed or current["new_full_fit"] is not (index > first)
                    or replay_fit["reused_stage_a"] is not (index == first)):
                raise RuntimeError("The C1 Current-U replay is incomplete or unsealed")
            verify_files(replay, replay_fit["files"])
            if index > first:
                fit = replay_fit["fit"]
                files = replay_fit["files"]
                seconds = replay_fit["training_timing"]["training_validation_checkpoint_seconds"]
                if ((fit["method"], fit["outer_seed"], fit["round"], fit["member"], fit["train_rows"])
                        != ("current_ivr", seed, index, 0, budget)
                        or fit["test_labels_used_for_fit_or_checkpoint_selection"] != 0
                        or fit["test_graph_label_state"] != "zero_sentinel"
                        or any(fit[key] != source_fit["fit"][key] for key in (
                            "initialization_seed", "initialization_hash", "train_ids_hash", "validation_ids_hash"))
                        or "model/history.csv" not in files or "model/fit_audit.json" not in files
                        or "model/timing.json" not in files or not np.isfinite(seconds) or seconds <= 0):
                    raise RuntimeError(f"Expected an actual C1 full fit at {replay}")

            checks = {"ordered_l_and_u_equal": (
                          np.array_equal(checked_array(source, source_fit, "labeled_indices"), labeled)
                          and np.array_equal(checked_array(source, source_fit, "unlabeled_indices"), pool)),
                      "ordered_validation_equal": np.array_equal(
                          checked_array(source, source_fit, "validation_indices"), validation),
                      "checkpoint_tensor_state_equal": (source_fit["fit"]["checkpoint_state_hash"]
                                                        == replay_fit["fit"]["checkpoint_state_hash"]),
                      "fixed_q50_equal": np.array_equal(checked_array(source, source_fit, "validation_predictions")[:, (1, 4)],
                                                        checked_array(replay, replay_fit, "validation_predictions")[:, (1, 4)])}
            evidence = {"C1_fit_receipt_sha256": fit_sha,
                        "archive_fit_receipt_sha256": sha256_file(source / "fit_receipt.json")}
            if index < last:
                archived_choice = read(source / "selection_receipt.json")
                choice_path = replay / "selection_receipt.json"
                replayed_choice = read(choice_path)
                pair_path = path.with_name(f"paired_round_{index:02d}.json")
                pair = read(pair_path)
                choice_sha = sha256_file(choice_path)
                if (sha256_file(pair_path) != complete["pair_seals_sha256"][index - first]
                        or pair["seed"] != seed or pair["source_budget"] != budget
                        or pair["test_truth_access_count"] != 0 or pair["arms"]["current_ivr"] != choice_sha):
                    raise RuntimeError(f"Missing C1 two-arm seal at {replay}")
                verify_files(replay, replayed_choice["files"])
                next_l, next_u, _ = verify_transition(replay, {}, identity, replay / "fit_receipt.json",
                                                       labeled, pool, ids, validation)
                next_round = replay.with_name(f"round_{index + 1:02d}")
                next_fit = read(next_round / "fit_receipt.json")
                if (not np.array_equal(checked_array(next_round, next_fit, "labeled_indices"), next_l)
                        or not np.array_equal(checked_array(next_round, next_fit, "unlabeled_indices"), next_u)):
                    raise RuntimeError(f"C1 ordered transition does not reach next fit at {replay}")
                checks["ordered_B32_equal"] = archived_choice["outgoing_ids"] == replayed_choice["outgoing_ids"]
                evidence.update(C1_selection_receipt_sha256=choice_sha,
                                C1_pair_receipt_sha256=sha256_file(pair_path))
            for directory, fit in ((source, source_fit), (replay, replay_fit)):
                checkpoint = directory / "model/best.pt"
                if sha256_file(checkpoint) != fit["fit"]["checkpoint_sha256"]:
                    raise RuntimeError(f"Post-seal checkpoint bytes differ at {directory}")
                load_model(checkpoint, fit["fit"]["checkpoint_state_hash"])
            rounds.append({"seed": seed, "budget": budget, "target_physical_uuid": expected_uuid,
                           "new_current_u_refit_verified": index > first, **checks, **evidence,
                           "passes_exact_parity": all(checks.values())})
    return {"scientific_archive_lineage": lineage, "paired_C1_rounds": rounds,
            "target_physical_uuid": expected_uuid, "qualification": contract["qualification"],
            "C1_contract_sha256": sha256_file(late / "contract.json"),
            "C1_complete_sha256": sha256_file(late / "complete.json"), "C1_seed_complete_sha256": seed_completion,
            "passes_observed_exact_cross_device_parity": all(row["passes_exact_parity"] for row in rounds),
            "scope": "Measured C1 parity at L1229–1325 plus the complete historical V3 route audit.",
            "test_truth_access_count": 0, "new_fits": 0}


def require_reuse_proof(proof):
    """Fail closed when any registered seed, fit, exact q50 or selection is absent."""
    first, last = WINDOWS["late"]
    expected = [(seed, budget) for seed in SEEDS for budget in range(first, last + 1, 32)]
    rows = proof["paired_C1_rounds"]
    if (proof["scientific_archive_lineage"]["status"] != "PASS"
            or proof["scientific_archive_lineage"]["target"] != WINDOWS["full"][1]
            or proof["test_truth_access_count"] != 0
            or proof["passes_observed_exact_cross_device_parity"] is not True
            or [(row["seed"], row["budget"]) for row in rows] != expected
            or any(row["target_physical_uuid"] != proof["target_physical_uuid"]
                   or row["new_current_u_refit_verified"] is not (row["budget"] > first)
                   or any(row.get(key) is not True for key in ("passes_exact_parity", "ordered_l_and_u_equal",
                                                               "ordered_validation_equal", "checkpoint_tensor_state_equal",
                                                               "fixed_q50_equal"))
                   or (row["budget"] < last and row.get("ordered_B32_equal") is not True)
                   for row in rows)):
        raise RuntimeError("Archived Current-U reuse requires exact C1 ordered state, q50, tensor and B32 parity on every seed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v3", "archive-authorization", "late", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--expected-uuid", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        result = verify(args.v3, args.archive_authorization, args.late, args.expected_uuid)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
