"""Qualify alternate CUDA hardware by replaying existing Random L365 fits."""

from __future__ import annotations

import argparse
import fcntl
import math
from pathlib import Path
import statistics
import time

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.active_learning_v2.sequential_acquisition import validate_trajectory_transition
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics

from .run_cuda import bind_cuda_before_runtime, legacy_adapter, physical_gpu_lease, predict, verified_cuda_uuid
from .states import PREREG, STUDY, check_inputs, load_model

CONFIG_FILE = STUDY / "CUDA_HARDWARE_PARITY_CONFIG.json"
REFERENCE_FILE = STUDY / "CUDA_HARDWARE_PARITY_REFERENCE.json"
CONFIG_SHA256 = "af6f3d8ce8111f1a420023129e191cb50d4b1d746326e16388aef18693990e88"
REFERENCE_SHA256 = "20022a82847e9c8c4ebe56de98c599511f9a518bc913a89d3cce4267d37b3d91"
SEEDS = (157, 887, 2357, 6101, 12203)


def checked_source(context, source, known):
    """Bind the historical selected batch and both ordered states before reading labels."""
    before, after = known["round_00"], known["round_01"]
    start, final = before["input"], after["input"]
    root = source / f"random-{context.seed}" / "rounds/random"
    source_before, source_after = root / "round_00", root / "round_01"
    if tuple(seq._json(directory / "contract.json") for directory in (source_before, source_after)) != (before, after):
        raise RuntimeError("live GPFS contracts differ from the verified local CUDA archive")
    if (after["status"] != "FROZEN_BEFORE_TEST_TRUTH"
            or after["test_truth_access_count"] != 0 or start["test_truth_access_count"] != 0
            or final["test_truth_access_count"] != 0
            or context.training_config() != final["training_config"]
            or context.preprocessing["target_scales"] != final["endpoint_scales"]
            or context.preprocessing["target_scale_fit_ids_hash"] != final["endpoint_scales_fit_ids_hash"]
            or final["outer_seed"] != context.seed or final["active_label_count"] != 365
            or final["method"] != "random" or final["round"] != 1):
        raise RuntimeError("reference training, scaler or label policy differs")
    needed = ("labeled_indices.npy", "unlabeled_indices.npy", "model/best.pt", "model/fit_audit.json")
    for name in needed:
        if sha256_file(source_after / name) != after["files"][name]:
            raise RuntimeError(f"reference file checksum differs: {name}")
    selected_path = source_before / "acquisition_artifacts/selected_next_batch.csv"
    if sha256_file(selected_path) != before["files"]["acquisition_artifacts/selected_next_batch.csv"]:
        raise RuntimeError("reference selection bytes differ")
    selected = pd.read_csv(selected_path, dtype={"sample_id": str}).sample_id.tolist()
    if (len(selected) != 32 or len(set(selected)) != 32 or selected != known["selected_ids"]
            or stable_hash(selected) != before["outgoing_selected_ids_hash"]
            or stable_hash(selected) != final["incoming_selected_ids_hash"]):
        raise RuntimeError("first Random B32 batch order does not match reference")
    old_l, old_u = map(context.ids, (context.roles["l0"], context.roles["u0"]))
    train = np.load(source_after / "labeled_indices.npy", allow_pickle=False)
    pool = np.load(source_after / "unlabeled_indices.npy", allow_pickle=False)
    now_l, now_u = map(context.ids, (train, pool))
    validate_trajectory_transition(old_l, old_u, selected, now_l, now_u)
    for labels, label_inputs in (((old_l, old_u), start), ((now_l, now_u), final)):
        for ids, order_key, set_key in zip(labels, ("ordered_L_t_hash", "ordered_U_t_hash"),
                                          ("L_t_ids_hash", "U_t_ids_hash"), strict=True):
            if stable_hash(ids) != label_inputs[order_key] or ids_hash(ids) != label_inputs[set_key]:
                raise RuntimeError("ordered physical label/candidate IDs differ")
    fit = known["fit"]
    validation_hash = ids_hash(context.ids(context.roles["validation"]))
    if (seq._json(source_after / "model/fit_audit.json") != fit
            or fit["validation_ids_hash"] != validation_hash or fit["train_ids_hash"] != final["L_t_ids_hash"]
            or fit["fit_contract_hash"] != after["evaluation_fit_contract_hash"]
            or fit["checkpoint_sha256"] != after["checkpoint_sha256"]
            or fit["checkpoint_state_hash"] != after["checkpoint_state_hash"]
            or fit["test_labels_used_for_fit_or_checkpoint_selection"] != 0
            or fit["test_graph_label_state"] != "zero_sentinel"):
        raise RuntimeError("reference checkpoint, fit or validation IDs do not match")
    return train, selected, source_after / "model/best.pt"


def metric_delta(actual, target, scales):
    delta = {name: actual[name] - value for name, value in target.items()}
    normalized = {
        f"{endpoint}_{metric}_normalized": delta[f"{endpoint}_{metric}"] / scales[endpoint]
        for endpoint in ("V1", "V2") for metric in ("rmse", "mae")
    }
    if any(not math.isfinite(value) for value in delta.values()):
        raise RuntimeError("hardware reference produced nonfinite validation metrics")
    return {**delta, **normalized}


def metric_gate(delta, config, prefix):
    endpoints = ("V1", "V2")
    return {
        "combined_nrmse": abs(delta["combined_normalized_rmse"])
        <= config[f"{prefix}_max_combined_nrmse_delta"],
        "endpoint_rmse_mae_standardized": max(
            abs(delta[f"{endpoint}_{metric}_normalized"]) for endpoint in endpoints for metric in ("rmse", "mae")
        ) <= config[f"{prefix}_max_normalized_endpoint_rmse_or_mae_delta"],
        "endpoint_r2": max(abs(delta[f"{endpoint}_r2"]) for endpoint in endpoints)
        <= config[f"{prefix}_max_endpoint_r2_delta"],
    }


def evaluate(context, path, checkpoint_state):
    model = load_model(path, checkpoint_state)
    values = predict(model, context, context.roles["validation"])
    return point_metrics(context.validation_truth, values, context.preprocessing["target_scales"])


def run_seed(args, seed, known, config):
    started = time.perf_counter()
    out = args.output / f"seed_{seed}"
    out.mkdir(exist_ok=True)
    receipt_path = out / "seed_parity.json"
    context = seq.SequentialSeedContext(seed, seq._partition(seed), out / "context", PREREG)
    train, selected, reference_path = checked_source(context, args.anchor_root, known)
    anchor = known["round_01"]
    reference_fit = known["fit"]
    if receipt_path.exists():
        receipt = seq._json(receipt_path)
        if (receipt["archive_round_contract_hash"] != stable_hash(anchor)
                or receipt["refit"]["checkpoint_sha256"] != sha256_file(out / "model/best.pt")
                or receipt["fit_audit_sha256"] != sha256_file(out / "model/fit_audit.json")):
            raise RuntimeError("sealed replay receipt differs from output files")
        return receipt
    reference = evaluate(context, reference_path, reference_fit["checkpoint_state_hash"])
    store = context.new_method_store()
    store.freeze_acquisitions(selected)
    truth = np.vstack((context.l0_truth, store.reveal(selected, "after_acquisition_fit")))
    model_directory = out / "model"
    refit = context.fit(method="random", round_index=1, labeled_indices=train, labeled_truth=truth,
                        runtime=model_directory, prediction_indices=context.roles["validation"])
    for key in ("initialization_seed", "initialization_hash", "train_ids_hash", "validation_ids_hash",
                "train_rows", "validation_rows", "model_variant", "parameter_count",
                "test_labels_used_for_fit_or_checkpoint_selection", "test_graph_label_state"):
        if refit[key] != reference_fit[key]:
            raise RuntimeError(f"replay fit does not meet exact reference identity: {key}")
    after = evaluate(context, model_directory / "best.pt", refit["checkpoint_state_hash"])
    history = pd.read_csv(model_directory / "history.csv")
    best = history.loc[history.validation_selection_score.idxmin()]
    selected_delta = abs(after["combined_normalized_rmse"] - refit["best_validation_combined_normalized_rmse"])
    history_pass = (selected_delta <= config["refit_checkpoint_to_its_own_history_max_combined_nrmse_delta"]
                    and int(best.epoch) == refit["best_epoch"] and len(history) == refit["epochs_run"])
    if any(row["roles"] == "test" for row in store.audit):
        raise RuntimeError("historical replay accessed test truth")
    scales = context.preprocessing["target_scales"]
    fixed_delta, refit_delta = (metric_delta(metrics, known["validation"], scales) for metrics in (reference, after))
    fixed_gate = metric_gate(fixed_delta, config, "fixed_checkpoint")
    refit_gate = metric_gate(refit_delta, config, "refit")
    receipt = {
        "seed": seed, "archive_sha256": known["archive_sha256"], "archive_round_contract_hash": stable_hash(anchor),
        "L_ids_hash": refit["train_ids_hash"], "U_ids_hash": anchor["input"]["U_t_ids_hash"],
        "validation_ids_hash": refit["validation_ids_hash"], "historical_selected_ids_hash": stable_hash(selected),
        "archived_historical_validation": known["validation"], "historical_checkpoint_on_new_hardware": reference,
        "refit_validation": after, "fixed_checkpoint_delta": fixed_delta, "refit_delta": refit_delta,
        "refit_checkpoint_history_combined_abs_delta": selected_delta, "own_history_gate": history_pass,
        "fixed_checkpoint_gate": fixed_gate, "refit_gate": refit_gate,
        "checkpoint_bytes_equal": refit["checkpoint_sha256"] == reference_fit["checkpoint_sha256"],
        "checkpoint_tensors_equal": refit["checkpoint_state_hash"] == reference_fit["checkpoint_state_hash"],
        "historical_fit": reference_fit, "refit": refit, "best_epoch_delta": refit["best_epoch"] - reference_fit["best_epoch"],
        "fit_audit_sha256": sha256_file(model_directory / "fit_audit.json"),
        "seed_pass": history_pass and all(fixed_gate.values()) and all(refit_gate.values()),
        "label_access_audit": store.audit, "test_truth_access_count": 0,
        "elapsed_seconds": time.perf_counter() - started,
    }
    seq._write_json_once(receipt_path, receipt)
    print(f"PARITY seed={seed} pass={receipt['seed_pass']} refit_delta={refit_delta['combined_normalized_rmse']:+.8f}",
          flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-root", type=Path, required=True,
                        help="Original official trajectories directory with random-{seed} subdirectories.")
    parser.add_argument("--lease-root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bind_cuda_before_runtime(args.gpu)
    args.output = args.output.resolve()
    if any(args.output.is_relative_to(path.resolve()) for path in (args.anchor_root, args.lease_root, STUDY)):
        parser.error("use a fresh output directory outside the historical trajectory and lease roots")
    if (sha256_file(CONFIG_FILE), sha256_file(REFERENCE_FILE)) != (CONFIG_SHA256, REFERENCE_SHA256):
        raise RuntimeError("frozen hardware-parity config or reference changed")
    config = seq._json(CONFIG_FILE)
    source = seq._json(REFERENCE_FILE)
    if tuple(config["seeds"]) != SEEDS or set(source) != {str(seed) for seed in SEEDS}:
        raise RuntimeError("hardware-parity seed roster changed")
    check_inputs()
    legacy = legacy_adapter()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".parity.lock").open("a") as worker_lock:
        fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with physical_gpu_lease(args.lease_root, args.gpu) as expected_uuid:
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            gpu_uuid = verified_cuda_uuid(device, expected_uuid)
            manifest = {
                "config_sha256": CONFIG_SHA256, "reference_sha256": REFERENCE_SHA256,
                "source_sha256": sha256_file(Path(__file__)), "gpu": torch.cuda.get_device_name(device),
                "gpu_uuid": gpu_uuid, "device_capability": list(torch.cuda.get_device_capability(device)), "packages": packages,
                "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "seed_roster": list(SEEDS), "executed_use": "hardware-only engineering replay",
            }
            seq._write_json_once(args.output / "parity_run_contract.json", manifest)
            with legacy.cuda_adapter(device):
                receipts = [run_seed(args, seed, source[str(seed)], config) for seed in SEEDS]
            mean_abs = statistics.mean(abs(row["refit_delta"]["combined_normalized_rmse"]) for row in receipts)
            passed = [row["seed"] for row in receipts if row["seed_pass"]]
            status = "PASS" if (tuple(passed) == SEEDS and mean_abs <= config["refit_mean_absolute_combined_nrmse_delta"]) else "NO_GO"
            result = {
                **manifest, "status": status, "seeds": list(SEEDS), "passed_seeds": passed,
                "parity_refits": len(receipts), "test_truth_access_count": 0, "mean_absolute_combined_nrmse_delta": mean_abs,
                "per_seed_receipts": {str(seed): sha256_file(args.output / f"seed_{seed}/seed_parity.json") for seed in SEEDS},
            }
            seq._write_json_once(args.output / "hardware_parity.json", result)
            print(f"HARDWARE_PARITY {status} five-seed mean absolute drift {mean_abs:.8f}", flush=True)
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
