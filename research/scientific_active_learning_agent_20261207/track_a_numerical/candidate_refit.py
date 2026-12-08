"""Run the first, pilot-scoped full-pool training-aware comparison at both origins."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import numpy as np

from . import pilot
from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json
from studies.active_learning.numerical_al_v2_20261127 import run_cuda as cuda
from studies.active_learning.numerical_al_v2_20261127.states import PREREG, check_inputs


METHOD = "ta_loss_contrast_ivr_r0"
BASELINES = {333: "current_ivr", 525: "handoff_ivr"}


def execute(args, uuid):
    check_inputs()
    legacy = cuda.legacy_adapter()
    legacy.frozen_inputs()
    device = legacy.configure_device()
    cuda.verified_cuda_uuid(device, uuid)
    prior = pilot.read(args.pilot / "contract.json")
    parity = pilot.read(args.pilot / "training_parity.json")
    forwards = pilot.read(args.pilot / "forward_parity.json")
    pilot.require(
        prior["gpu_uuid"] == uuid and prior["seed"] == args.seed
        and parity["passed"] and all(row["passed"] for row in forwards.values()),
        "The selected GPU has no seed-157 replay and checkpoint qualification",
    )
    screen = pilot.read(args.screen)
    pilot.require(screen["qualification"] == "x_only_full_pool_screen"
                  and screen["test_truth_access_count"] == 0, "The full-pool screen is absent")
    context = seq.SequentialSeedContext(args.seed, seq._partition(args.seed), args.output / "context", PREREG)
    choices = {}
    for state in screen["states"]:
        budget = state["budget"]
        pilot.require(budget in BASELINES and budget not in choices and state["seed"] == args.seed
                      and state["current_U_labels_read"] == state["test_labels_read"] == 0,
                      "Unexpected screen state or label access")
        branch = pilot.transition(args, context, budget, BASELINES[budget])
        choice, = (row for row in state["methods"] if row["method"] == METHOD)
        source = branch["source"]
        pool = source["arrays"]["unlabeled_indices"]
        ids = context.ids(choice["positions"])
        picked = pool[pilot.cuda_locations(ids, context.ids(pool))]
        pilot.require(
            state["checkpoint_sha256"] == source["record"]["fit"]["checkpoint_sha256"]
            and state["pool_rows"] == len(pool)
            and state["ordered_pool_sha256"] == stable_hash(pool.tolist())
            and np.array_equal(picked, choice["positions"])
            and set(picked) != set(branch["batch"]),
            f"L{budget} is not a distinguishable B32 from the same source",
        )
        choices[budget] = (branch, picked, ids)
    pilot.require(set(choices) == set(BASELINES), "Both prespecified origins must qualify")
    contract = {
        "device_uuid": uuid, "seed": args.seed, "source_sha256": sha256_file(Path(__file__)),
        "pilot_code_sha256": sha256_file(Path(pilot.__file__)),
        "screen_sha256": sha256_file(args.screen), "gpu_qualification_sha256": sha256_file(args.pilot / "training_parity.json"),
        "method": METHOD, "maximum_main_fits": 2, "test_truth_access_count": 0,
        "states": {str(budget): {
            "selected_ids_before_reveal": ids, "source_fit_receipt_sha256": sha256_file(arm["source"]["path"]),
            "historical_baseline_outcome_receipt_sha256": sha256_file(arm["outcome"]["path"]),
        } for budget, (arm, _, ids) in choices.items()},
    }
    seq._write_json_once(args.output / "contract.json", contract)
    started = time.perf_counter()
    with legacy.cuda_adapter(device):
        for budget, (arm, picked, ids) in choices.items():
            directory = args.output / f"L{budget}"
            labeled = arm["source"]["arrays"]["labeled_indices"]
            round_index = (budget - 333) // 32 + 1
            audit, prediction = pilot.fit(context, directory, np.r_[labeled, picked], round_index)
            base = arm["source"]["arrays"]["validation_predictions"]
            prior = arm["outcome"]["arrays"]["validation_predictions"]
            np.savez_compressed(directory / "development_predictions.npz", indices=context.roles["validation"],
                                baseline=base, current_ivr=prior, candidate=prediction)
            result = {
                "budget": budget, "selected_ids": ids,
                "common_baseline_b32_overlap": len(set(picked) & set(arm["batch"])),
                "point_metrics": {key: pilot.point(context, output) for key, output
                                  in (("start", base), ("current_ivr", prior), ("candidate", prediction))},
                "training_seconds": audit["training_seconds"], "best_epoch": audit["best_epoch"],
                "epochs_run": audit["epochs_run"], "test_truth_access_count": 0,
                "predictions_sha256": sha256_file(directory / "development_predictions.npz"),
            }
            atomic_json(directory / "result.json", result)
            print(f"SEALED L{budget}/{METHOD} to L{budget + 32}", flush=True)
    atomic_json(args.output / "completed.json", {
        "main_fits": 2, "reused_current_ivr_fits": 2, "wall_seconds": time.perf_counter() - started,
        "test_truth_access_count": 0, "api_calls": 0,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v4", "task-b", "pilot", "screen", "lease-root", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--gpu", required=True, type=int)
    args = parser.parse_args()
    args.seed = pilot.SEED
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    uuid = cuda.bind_cuda_before_runtime(args.gpu)
    pilot.require(args.lease_root.name == uuid, "Lease directory must match the live physical GPU")
    pilot.require(
        all(not args.output.is_relative_to(path) and not path.is_relative_to(args.output)
            for path in (args.v4, args.task_b, args.pilot, args.screen, args.lease_root)),
        "The candidate refit output must be isolated from its sources and GPU lock",
    )
    with cuda.physical_gpu_lease(args.lease_root, args.gpu):
        execute(args, uuid)


if __name__ == "__main__":
    main()
