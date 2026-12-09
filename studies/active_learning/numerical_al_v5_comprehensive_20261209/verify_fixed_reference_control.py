"""Check C1 refit evidence before considering reuse of the archived C2 control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v3_long_horizon_20261129.phase_integrity import audit_phase, checked_array

from .run_fixed_reference import SEEDS, WINDOWS, budget_round


def read(path):
    return json.loads(path.read_text())


def verify(v3, authorization, late, expected_uuid):
    contract = read(late / "contract.json")
    terminal = read(late / "complete.json")
    if (contract["mode"] != "late" or tuple(contract["seeds"]) != SEEDS
            or tuple(terminal["seeds"]) != SEEDS or terminal["test_truth_access_count"] != 0
            or sha256_file(late / "per_round.csv") != terminal["per_round_sha256"]
            or contract["qualification"]["gpu_uuid"] != expected_uuid):
        raise RuntimeError("Only a sealed, five-seed C1 run on the target physical GPU can qualify the archived control")

    lineage = audit_phase(v3, 1485, extension_authorization=authorization)
    if contract["V3_completion_sha256"] != lineage["completion_sha256"]:
        raise RuntimeError("The C1 job and C2 historical comparison refer to different V3 archives")
    first, last = map(budget_round, WINDOWS["late"])
    rounds = []
    for seed in SEEDS:
        path = late / f"seed_{seed}" / "complete.json"
        complete = read(path)
        arm = late / "rounds" / f"seed_{seed}" / "current_ivr"
        archive = v3 / "rounds" / f"gradient_ivr32-{seed}"
        fit_by_budget = {row["budget"]: row for row in complete["per_round_metrics"] if row["method"] == "current_ivr"}
        for index in range(first, last + 1):
            rel = Path(f"round_{index:02d}")
            source, replay = archive / rel, arm / rel
            source_fit, replay_fit = read(source / "fit_receipt.json"), read(replay / "fit_receipt.json")
            budget = 333 + 32 * index
            current = fit_by_budget[budget]
            if (current["fit_sha256"] != sha256_file(replay / "fit_receipt.json")
                    or replay_fit["test_truth_access_count"] != 0 or source_fit["test_truth_access_count"] != 0
                    or current["new_full_fit"] != (index > first)):
                raise RuntimeError("The C1 Current-U replay is incomplete or unsealed")

            checks = {"ordered_l_and_u_equal": all(np.array_equal(checked_array(source, source_fit, name),
                                                                 checked_array(replay, replay_fit, name))
                                                   for name in ("labeled_indices", "unlabeled_indices")),
                      "checkpoint_tensor_state_equal": (source_fit["fit"]["checkpoint_state_hash"]
                                                        == replay_fit["fit"]["checkpoint_state_hash"]),
                      "fixed_q50_equal": np.array_equal(checked_array(source, source_fit, "validation_predictions")[:, (1, 4)],
                                                        checked_array(replay, replay_fit, "validation_predictions")[:, (1, 4)])}
            if index < last:
                archived_choice = read(source / "selection_receipt.json")
                replayed_choice = read(replay / "selection_receipt.json")
                checks["ordered_B32_equal"] = archived_choice["outgoing_ids"] == replayed_choice["outgoing_ids"]
            for directory, fit in ((source, source_fit), (replay, replay_fit)):
                if sha256_file(directory / "model/best.pt") != fit["fit"]["checkpoint_sha256"]:
                    raise RuntimeError(f"Post-seal checkpoint bytes differ at {directory}")
            rounds.append({"seed": seed, "budget": budget, "target_physical_uuid": expected_uuid,
                           "new_current_u_refit_verified": index > first, **checks,
                           "passes_exact_parity": all(checks.values())})
    return {"scientific_archive_lineage": lineage, "paired_C1_rounds": rounds,
            "passes_observed_exact_cross_device_parity": all(row["passes_exact_parity"] for row in rounds),
            "scope": "Measured C1 parity at L1229–1325 plus the complete historical V3 route audit.",
            "test_truth_access_count": 0, "new_fits": 0}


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
