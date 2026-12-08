"""Qualified paired continuation of four already observed B32 batches."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from src.qgeognn_al.active_learning_v2 import runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.training.predictor import atomic_json
from studies.active_learning.numerical_al_v2_20261127 import run_cuda as cuda
from studies.active_learning.numerical_al_v2_20261127.states import PREREG, check_inputs, load_model


SEED = 157
ARMS = {
    333: ("current_ivr", "purellm_replay"),
    525: ("handoff_ivr", "historical_replay"),
}
Q50 = (1, 4)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text())


def bound_round(directory, context, budget):
    path = directory / "fit_receipt.json"
    record = read(path)
    fit = record["fit"]
    require(
        record["seed"] == context.seed and record["active_labels"] == budget
        and record["round"] == (budget - 333) // 32
        and not record["test_truth_access_count"]
        and not fit.get("test_labels_used_for_fit_or_checkpoint_selection", 0)
        and fit.get("test_graph_label_state", "zero_sentinel") == "zero_sentinel",
        f"Wrong archived training scope: {path}",
    )
    arrays = {}
    for field in ("labeled_indices", "unlabeled_indices", "validation_indices", "validation_predictions"):
        artifact = directory / f"{field}.npy"
        require(sha256_file(artifact) == record["files"][artifact.name], f"Unbound array: {artifact}")
        arrays[field] = np.load(artifact, allow_pickle=False)
    checkpoint = directory / "model/best.pt"
    require(sha256_file(checkpoint) == fit["checkpoint_sha256"], f"Unbound checkpoint: {checkpoint}")
    labeled, pool = arrays["labeled_indices"], arrays["unlabeled_indices"]
    labeled_ids = context.ids(labeled)
    validation_ids = context.ids(context.roles["validation"])
    require(
        len(labeled) == budget
        and np.array_equal(labeled[:333], context.roles["l0"])
        and np.array_equal(np.sort(np.r_[labeled, pool]), np.sort(context.outer))
        and stable_hash(labeled_ids) == record["labeled_ids_hash"]
        and stable_hash(context.ids(pool)) == record["pool_ids_hash"]
        and ("train_ids_hash" not in fit or fit["train_ids_hash"] == ids_hash(labeled_ids))
        and np.array_equal(arrays["validation_indices"], context.roles["validation"])
        and ("validation_ids_hash" not in fit or fit["validation_ids_hash"] == ids_hash(validation_ids))
        and arrays["validation_predictions"].shape == (416, 6)
        and np.isfinite(arrays["validation_predictions"]).all(),
        f"Archived row identity mismatch: {path}",
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    require(
        payload["preprocessing"]["target_scales"] == context.preprocessing["target_scales"]
        and payload["preprocessing"]["scaler"] == context.preprocessing["scaler"],
        f"Archived scale or X preprocessor differs: {checkpoint}",
    )
    return {"path": path, "record": record, "arrays": arrays, "checkpoint": checkpoint}


def endpoint_paths(args, budget, arm):
    start = (budget - 333) // 32
    if budget == 333:
        phase = "phase_A" if arm == "current_ivr" else "phase_D"
        directory = args.v4 / phase / "rounds" / f"common-{arm}-{args.seed}"
    else:
        directory = args.task_b / "rounds" / f"{arm}-{args.seed}"
    return tuple(directory / f"round_{index:02d}" for index in (start, start + 1))


def transition(args, context, budget, arm):
    source, outcome = endpoint_paths(args, budget, arm)
    before, after = (bound_round(path, context, count) for path, count in ((source, budget), (outcome, budget + 32)))
    select_path = source / "selection_receipt.json"
    reveal_path = source / "reveal_receipt.json"
    selection = read(select_path)
    reveal = read(reveal_path)
    ids = selection["outgoing_ids"]
    labeled = before["arrays"]["labeled_indices"]
    pool = before["arrays"]["unlabeled_indices"]
    positions = cuda_locations(ids, context.ids(pool))
    batch = pool[positions]
    require(
        selection["fit_receipt_sha256"] == sha256_file(before["path"])
        and reveal["selection_receipt_sha256"] == sha256_file(select_path)
        and not selection["test_truth_access_count"] and not reveal["test_truth_access_count"]
        and reveal["label_access"]["acquisitions_frozen"]
        and reveal["label_access"]["requested_ids_hash"] == ids_hash(ids)
        and reveal["selected_ids_ordered_hash"] == stable_hash(ids)
        and np.array_equal(after["arrays"]["labeled_indices"], np.r_[labeled, batch])
        and np.array_equal(after["arrays"]["unlabeled_indices"], pool[~np.isin(pool, batch)]),
        f"Archived B32 and fits do not bind: {source}",
    )
    return {
        "arm": arm, "source": before, "outcome": after, "batch": batch,
        "revealed_ids": ids, "selection_sha256": sha256_file(select_path),
        "reveal_sha256": sha256_file(reveal_path),
    }


def cuda_locations(ids, pool_ids):
    from studies.active_learning.numerical_al_v3_long_horizon_20261129.run_v3 import b32_positions

    return b32_positions(ids, pool_ids)


def point(context, outputs):
    return point_metrics(context.validation_truth, outputs, context.preprocessing["target_scales"])


def compatibility(context, predicted, archived, config, prefix):
    current, original = point(context, predicted), point(context, archived)
    delta = {"combined_nrmse": abs(current["combined_normalized_rmse"] - original["combined_normalized_rmse"])}
    passed = delta["combined_nrmse"] <= config[f"{prefix}_max_combined_nrmse_delta"]
    for endpoint, scale in context.preprocessing["target_scales"].items():
        for name in ("rmse", "mae", "r2"):
            field = f"{endpoint}_{name}"
            delta[field] = abs(current[field] - original[field]) / (1 if name == "r2" else scale)
            gate = f"{prefix}_max_endpoint_r2_delta" if name == "r2" else f"{prefix}_max_normalized_endpoint_rmse_or_mae_delta"
            passed = passed and delta[field] <= config[gate]
    return {
        "passed": passed, "metric_absolute_deltas": delta,
        "q50_max_absolute_delta_ml": float(np.max(np.abs(predicted[:, Q50] - archived[:, Q50]))),
        "current": current, "archived": original,
    }


def forward_archive(context, archive, parity):
    model = load_model(archive["checkpoint"], archive["record"]["fit"]["checkpoint_state_hash"])
    current = cuda.predict(model, context, context.roles["validation"])
    return compatibility(context, current, archive["arrays"]["validation_predictions"], parity, "fixed_checkpoint")


def fit(context, destination, indices, round_index, source=None):
    store = context.new_method_store()
    added = context.ids(indices[333:])
    if added:
        store.freeze_acquisitions(added)
        extra = store.reveal(added, "after_acquisition_fit")
        labels = np.vstack((context.l0_truth, extra))
    else:
        labels = context.l0_truth
    require(all(row["roles"] in {"l0", "validation", "u0"} for row in store.audit), "Invalid label scope")
    archived_fit = None if source is None else source["record"]["fit"]
    warm_init = nullcontext() if source is None else patch.object(
        runner, "build_predictor", side_effect=lambda _: load_model(source["checkpoint"], archived_fit["checkpoint_state_hash"])
    )
    with warm_init:
        audit = context.fit(
            method=f"ta_pilot_{destination.name}", round_index=round_index,
            labeled_indices=indices, labeled_truth=labels, runtime=destination,
            prediction_indices=context.roles["validation"],
        )
    if archived_fit is not None:
        require(audit["initialization_hash"] == archived_fit["checkpoint_state_hash"], f"Warm start differs: {destination}")
    model = load_model(destination / "best.pt", audit["checkpoint_state_hash"])
    prediction = cuda.predict(model, context, context.roles["validation"])
    require(
        abs(point(context, prediction)["combined_normalized_rmse"] - audit["best_validation_combined_normalized_rmse"]) <= 2e-7,
        f"Best-fit receipt differs from prediction: {destination}",
    )
    return audit, prediction


def summarize_update(context, base, branch, control, full):
    scales = np.array([context.preprocessing["target_scales"][endpoint] for endpoint in ("V1", "V2")])
    baseline, warm, same, outcome = (values[:, Q50] for values in (base, branch, control, full))
    rmse = lambda values: float(np.sqrt(np.mean((values / scales) ** 2)))
    return {
        "warm_change_nrmse": rmse(warm - baseline),
        "same_L_change_nrmse": rmse(same - baseline),
        "full_change_nrmse": rmse(outcome - baseline),
        "warm_full_update_disagreement_nrmse": rmse(warm - outcome),
        "control_corrected_warm_change_nrmse": rmse(warm - same),
    }


def execute(args, uuid):
    started = time.perf_counter()
    check_inputs()
    legacy = cuda.legacy_adapter()
    legacy.frozen_inputs()
    device = legacy.configure_device()
    cuda.verified_cuda_uuid(device, uuid)
    context = seq.SequentialSeedContext(args.seed, seq._partition(args.seed), args.output / "context", PREREG)
    parity = read(cuda.STUDY / "CUDA_HARDWARE_PARITY_CONFIG.json")
    identity = {
        "seed": args.seed, "gpu_uuid": uuid, "control": "checkpoint_continuation_L_only_reset_adam",
        "training_config": context.training_config(), "warm_fits": 4, "controls": 2,
        "hardware_replay_fits": 1, "api_calls": 0, "test_truth_access_count": 0,
        "pilot_source_sha256": sha256_file(Path(__file__)),
    }
    states = {budget: [transition(args, context, budget, arm) for arm in names] for budget, names in ARMS.items()}
    for budget, arms in states.items():
        first, second = arms
        a, b = first["source"], second["source"]
        require(
            a["record"]["fit"]["checkpoint_sha256"] == b["record"]["fit"]["checkpoint_sha256"]
            and np.array_equal(a["arrays"]["labeled_indices"], b["arrays"]["labeled_indices"])
            and np.array_equal(a["arrays"]["unlabeled_indices"], b["arrays"]["unlabeled_indices"])
            and not np.array_equal(first["batch"], second["batch"]),
            f"L{budget}: mismatched common state or duplicate B32",
        )
    identity["endpoints"] = {
        f"L{budget}/{arm['arm']}": {
            "source": sha256_file(arm["source"]["path"]), "outcome": sha256_file(arm["outcome"]["path"]),
            "selection": arm["selection_sha256"], "reveal": arm["reveal_sha256"],
        } for budget, arms in states.items() for arm in arms
    }
    seq._write_json_once(args.output / "contract.json", identity)
    with legacy.cuda_adapter(device):
        qualify = {}
        for budget, arms in states.items():
            qualify[f"L{budget}/source"] = forward_archive(context, arms[0]["source"], parity)
            for arm in arms:
                qualify[f"L{budget}/{arm['arm']}/full"] = forward_archive(context, arm["outcome"], parity)
        atomic_json(args.output / "forward_parity.json", qualify)
        require(all(entry["passed"] for entry in qualify.values()), "Archived checkpoint forward qualification failed")
        print("PASS: archived checkpoint forward parity", flush=True)
        if args.forward_only:
            return
        replay_reference = states[333][0]["outcome"]
        audit, prediction = fit(context, args.output / "parity_replay",
                                replay_reference["arrays"]["labeled_indices"], 1)
        replay = compatibility(context, prediction, replay_reference["arrays"]["validation_predictions"], parity, "refit")
        replay["state_hash_equal"] = audit["checkpoint_state_hash"] == replay_reference["record"]["fit"]["checkpoint_state_hash"]
        replay["scope"] = "One seed-157 current-IVR L365 replay for pilot hardware qualification only"
        atomic_json(args.output / "training_parity.json", replay)
        require(replay["passed"], "Current-GPU training replay failed its frozen tolerances")
        print("PASS: single pilot-specific training replay", flush=True)
        for budget, arms in states.items():
            source = arms[0]["source"]
            inherited = source["arrays"]["labeled_indices"]
            root = args.output / f"L{budget}"
            current_round = (budget - 333) // 32 + 1
            control_audit, control = fit(context, root / "same_L", inherited, current_round, source)
            baseline = source["arrays"]["validation_predictions"]
            for arm in arms:
                location = root / arm["arm"]
                audit, warm = fit(context, location, np.r_[inherited, arm["batch"]], current_round, arm["source"])
                full = arm["outcome"]["arrays"]["validation_predictions"]
                np.savez_compressed(
                    location / "development_predictions.npz", indices=context.roles["validation"],
                    baseline=baseline, warm=warm, same_L=control, full=full, batch=arm["batch"],
                )
                result = {
                    **summarize_update(context, baseline, warm, control, full),
                    "points": {key: point(context, value) for key, value in
                               (("baseline", baseline), ("warm", warm), ("same_L", control), ("full", full))},
                    "arm": arm["arm"], "budget": budget, "selected_ids": arm["revealed_ids"],
                    "base_sha256": source["record"]["fit"]["checkpoint_sha256"],
                    "full_sha256": arm["outcome"]["record"]["fit"]["checkpoint_sha256"],
                    "warm_best_epoch": audit["best_epoch"], "warm_epochs": audit["epochs_run"],
                    "same_L_best_epoch": control_audit["best_epoch"], "same_L_epochs": control_audit["epochs_run"],
                    "prediction_sha256": sha256_file(location / "development_predictions.npz"),
                    "test_truth_access_count": 0,
                }
                atomic_json(location / "result.json", result)
                print(f"SEALED L{budget}/{arm['arm']}", flush=True)
    atomic_json(args.output / "completed.json", {
        "main_fits": 6, "hardware_replay_fits": 1, "paired_batches": 4,
        "gpu_uuid": uuid, "seed": args.seed, "test_truth_access_count": 0, "api_calls": 0,
        "wall_seconds": time.perf_counter() - started,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v4", "task-b", "lease-root", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--seed", type=int, choices=(SEED,), default=SEED)
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--forward-only", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    uuid = cuda.bind_cuda_before_runtime(args.gpu)
    require(args.lease_root.name == uuid, "The GPU lock directory must match the live physical UUID")
    require(
        all(not args.output.is_relative_to(path) and not path.is_relative_to(args.output)
            for path in (args.v4, args.task_b, args.lease_root)),
        "The pilot output must be separate from its sources and the lock directory",
    )
    with cuda.physical_gpu_lease(args.lease_root, args.gpu):
        execute(args, uuid)


if __name__ == "__main__":
    main()
