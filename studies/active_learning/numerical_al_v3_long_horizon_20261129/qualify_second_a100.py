"""Qualify the second A100 using five previously fitted V3 Random L685 states."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
from statistics import mean
import time

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.active_learning_v2.sequential_acquisition import deterministic_random_permutation
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics

from ..numerical_al_v2_20261127 import cuda_hardware_parity as parity
from ..numerical_al_v2_20261127 import run_cuda as cuda
from ..numerical_al_v2_20261127.states import PREREG, check_inputs
from .admission import _fit_contract, admit_trajectory, digest, formal_partition, gpu_key, read_json, require
from .phase_integrity import checked_array, verify_transition
from .run_v3 import BATCH_SIZE, CONFIG, FIRST_BUDGET, SEEDS, starting_round, verify_frozen_config, verify_release_paths


SECOND_A100 = "GPU-87c1461e-d8c7-dff0-ca5e-5fd0f25ff5ae"
METHOD = "random"
BUDGET = 685
ROUND = (BUDGET - FIRST_BUDGET) // BATCH_SIZE
FIT_FIELDS = (
    "fit_contract_hash", "initialization_seed", "initialization_hash", "train_ids_hash", "validation_ids_hash",
    "train_rows", "validation_rows", "model_variant", "parameter_count",
    "test_labels_used_for_fit_or_checkpoint_selection", "test_graph_label_state",
)


@dataclass
class Replay:
    context: seq.SequentialSeedContext
    labeled: np.ndarray
    truth: np.ndarray
    checkpoint: Path
    fit: dict
    validation: dict
    source: dict
    label_audit: list


def checked_fit(directory, identity, context, labeled, pool, anchor):
    path = directory / "fit_receipt.json"
    record = read_json(path)
    fit = record["fit"]
    validation = context.roles["validation"]
    require(all(record.get(key) == value for key, value in identity.items())
            and np.array_equal(checked_array(directory, record, "labeled_indices"), labeled)
            and np.array_equal(checked_array(directory, record, "unlabeled_indices"), pool)
            and np.array_equal(checked_array(directory, record, "validation_indices"), validation)
            and record["labeled_ids_hash"] == stable_hash(context.ids(labeled))
            and record["pool_ids_hash"] == stable_hash(context.ids(pool)), f"V3 round state differs: {directory}")
    require(fit["initialization_hash"] == anchor["initialization_hash"]
            and fit["initialization_seed"] == anchor["initialization_seed"]
            and fit["train_ids_hash"] == ids_hash(context.ids(labeled))
            and fit["validation_ids_hash"] == ids_hash(context.ids(validation))
            and fit["test_labels_used_for_fit_or_checkpoint_selection"] == 0
            and fit["test_graph_label_state"] == "zero_sentinel", f"V3 fit provenance differs: {directory}")
    require(record["reused_stage_a"] is (identity["round"] == starting_round(METHOD)),
            f"V3 fit changed whether the checkpoint was reused: {directory}")
    return path, record


def prepare_reference(args, seed, stage, root):
    context = seq.SequentialSeedContext(seed, formal_partition(seed), root / "context", PREREG)
    # Original Stage A binds the lineage to the first A100, independently of the second device's qualification.
    admitted = admit_trajectory(context, args.anchor_root, args.stage_a, METHOD, stage["gpu_uuid"], stage["packages"])
    route = args.run_root / "rounds" / f"{METHOD}-{seed}"
    source_path = route / "source.json"
    source = read_json(source_path)
    labeled, pool = admitted["labeled"], admitted["pool"]
    ids = context.partition.sample_id.astype(str).to_numpy()
    expected_permutation = deterministic_random_permutation(context.ids(context.roles["u0"]), seed)
    require((source["seed"], source["method"], source["round"], source["test_truth_access_count"])
            == (seed, METHOD, starting_round(METHOD), 0)
            and source["source_receipt_sha256"] == admitted["source_receipt_sha256"]
            and source["checkpoint_sha256"] == admitted["fit"]["checkpoint_sha256"]
            and source["checkpoint_state_hash"] == admitted["fit"]["checkpoint_state_hash"]
            and source["target_scales"] == context.preprocessing["target_scales"]
            and source["training"] == context.training_config()
            and source["context_hash"] == stable_hash(context.context_contract)
            and tuple(source["random_permutation"]) == expected_permutation, "V3 Random source differs from admission")

    proof = {}
    for index in range(starting_round(METHOD), ROUND + 1):
        directory = route / f"round_{index:02d}"
        identity = {"seed": seed, "method": METHOD, "round": index,
                    "active_labels": FIRST_BUDGET + BATCH_SIZE * index, "test_truth_access_count": 0}
        fit_path, record = checked_fit(directory, identity, context, labeled, pool, admitted["fit"])
        proof[str(index)] = {"fit_receipt_sha256": sha256_file(fit_path)}
        if index == ROUND:
            break
        labeled, pool, extra = verify_transition(directory, source, identity, fit_path, labeled, pool,
                                                 ids, context.roles["validation"])
        require(extra == 0, "Random reference unexpectedly used an auxiliary fit")
        for filename in ("selection_receipt.json", "reveal_receipt.json"):
            proof[str(index)][f"{filename.removesuffix('.json')}_sha256"] = sha256_file(directory / filename)

    fit = record["fit"]
    checkpoint = directory / "model/best.pt"
    digest(checkpoint, fit["checkpoint_sha256"], "source L685 checkpoint")
    require(record["files"]["model/best.pt"] == fit["checkpoint_sha256"], "checkpoint changed after fit seal")
    archived_predictions = checked_array(directory, record, "validation_predictions")
    require(archived_predictions.shape == (len(context.validation_truth), 6), "invalid original prediction support")
    archived_metrics = point_metrics(context.validation_truth, archived_predictions, context.preprocessing["target_scales"])
    require(archived_metrics["all_outputs_finite"] and all(np.isclose(value, record["validation"][key], atol=2e-7, rtol=0)
                                                           for key, value in archived_metrics.items()),
            "L685 archived validation metrics do not reproduce from the original predictions")
    selected = context.ids(labeled[len(context.l0_truth):])
    require(tuple(selected) == expected_permutation[:ROUND * BATCH_SIZE], "L685 truth is not the frozen nested support")
    # The selection and reveal chain was checked before accessing any previously revealed U0 target.
    store = context.new_method_store()
    store.freeze_acquisitions(selected)
    truth = np.vstack((context.l0_truth, store.reveal(selected, "after_acquisition_fit")))
    expected_contract = _fit_contract(context, source["context_hash"], METHOD, ROUND, labeled, truth, fit)
    require(expected_contract == fit["fit_contract_hash"], "L685 training contract does not reconstruct exactly")
    return Replay(context, labeled, truth, checkpoint, fit, record["validation"], {
        "seed": seed, "budget": BUDGET, "method": METHOD, "source_anchor_sha256": sha256_file(source_path),
        "stage_a_terminal_receipt_sha256": admitted["source_receipt_sha256"], "round_receipts": proof,
        "fit_contract_hash": expected_contract, "checkpoint_sha256": fit["checkpoint_sha256"],
        "checkpoint_state_hash": fit["checkpoint_state_hash"],
        "ordered_l_sha256": stable_hash(context.ids(labeled)), "ordered_u_sha256": stable_hash(context.ids(pool)),
        "ordered_validation_sha256": stable_hash(context.ids(context.roles["validation"])),
        "target_scales": context.preprocessing["target_scales"],
    }, store.audit)


def passes_history(values, fit, history, config):
    winner = history.loc[history.validation_selection_score.idxmin()]
    delta = abs(values["combined_normalized_rmse"] - fit["best_validation_combined_normalized_rmse"])
    passed = (delta <= config["refit_checkpoint_to_its_own_history_max_combined_nrmse_delta"]
              and int(winner.epoch) == fit["best_epoch"] and len(history) == fit["epochs_run"]
              and abs(float(winner.validation_selection_score) - fit["best_validation_combined_normalized_rmse"]) <= 2e-12)
    return passed, delta


def replay_seed(plan, output, config):
    started = time.perf_counter()
    receipt = output / "seed_parity.json"
    model = output / "model"
    if receipt.is_file():
        saved = read_json(receipt)
        require(saved["source"] == plan.source, "sealed replay refers to a different frozen input")
        for relative, expected in saved["model_files_sha256"].items():
            digest(model / relative, expected, "sealed parity model artifact")
        return saved
    context = plan.context
    forward = parity.evaluate(context, plan.checkpoint, plan.fit["checkpoint_state_hash"])
    refit = context.fit(method=METHOD, round_index=ROUND, labeled_indices=plan.labeled, labeled_truth=plan.truth,
                        runtime=model, member=0, prediction_indices=context.roles["validation"])
    require(all(refit[field] == plan.fit[field] for field in FIT_FIELDS), "refit scientific contract differs from original")
    refit_metrics = parity.evaluate(context, model / "best.pt", refit["checkpoint_state_hash"])
    history_pass, history_delta = passes_history(refit_metrics, refit, pd.read_csv(model / "history.csv"), config)
    deltas = [parity.metric_delta(metrics, plan.validation, context.preprocessing["target_scales"])
              for metrics in (forward, refit_metrics)]
    fixed_gate, refit_gate = (parity.metric_gate(delta, config, mode)
                             for delta, mode in zip(deltas, ("fixed_checkpoint", "refit"), strict=True))
    data = {
        "seed": context.seed, "source": plan.source, "original_validation": plan.validation,
        "fixed_checkpoint_forward": forward, "fixed_checkpoint_delta": deltas[0], "fixed_checkpoint_gate": fixed_gate,
        "refit_validation": refit_metrics, "refit_delta": deltas[1], "refit_gate": refit_gate,
        "refit_checkpoint_history_combined_abs_delta": history_delta, "own_history_gate": history_pass,
        "checkpoint_bytes_equal": refit["checkpoint_sha256"] == plan.fit["checkpoint_sha256"],
        "checkpoint_tensors_equal": refit["checkpoint_state_hash"] == plan.fit["checkpoint_state_hash"],
        "previous_fit": plan.fit, "refit": refit, "best_epoch_delta": refit["best_epoch"] - plan.fit["best_epoch"],
        "seed_pass": all(fixed_gate.values()) and all(refit_gate.values()) and history_pass,
        "model_files_sha256": {path.name: sha256_file(path) for path in sorted(model.iterdir()) if path.is_file()},
        "label_access_audit": plan.label_audit, "newly_revealed_candidate_labels": 0, "test_truth_access_count": 0,
        "elapsed_seconds": time.perf_counter() - started,
    }
    seq._write_json_once(receipt, data)
    print(f"42002 L685 parity seed={context.seed} pass={data['seed_pass']} refit_delta={deltas[1]['combined_normalized_rmse']:+.8f}", flush=True)
    return data


def decide(results, config):
    require(tuple(row["seed"] for row in results) == SEEDS, "all five frozen seeds are mandatory")
    passed = [row["seed"] for row in results if row["seed_pass"]]
    mean_abs = mean(abs(row["refit_delta"]["combined_normalized_rmse"]) for row in results)
    return ("PASS" if tuple(passed) == SEEDS and mean_abs <= config["refit_mean_absolute_combined_nrmse_delta"]
            else "NO_GO"), passed, mean_abs


def qualify(args):
    expected_uuid = SECOND_A100
    require(gpu_key(cuda.physical_gpu_uuid(args.gpu)) == gpu_key(expected_uuid), "slot is not the authorized second A100")
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "expected frozen CUBLAS workspace configuration")
    cuda.bind_cuda_before_runtime(args.gpu)
    require(not args.output.is_relative_to(args.run_root) and not args.run_root.is_relative_to(args.output),
            "engineering output must be independent of the original trajectory root")
    verify_release_paths(args.output, args.stage_a, args.anchor_root, args.lease_root)
    require(sha256_file(parity.CONFIG_FILE) == parity.CONFIG_SHA256, "existing frozen V2 parity thresholds changed")
    config = read_json(parity.CONFIG_FILE)
    check_inputs()
    legacy = cuda.legacy_adapter()
    stage = read_json(args.stage_a / "queue_contract.json")
    verify_frozen_config(stage)
    source_queue_path = args.run_root / "queue_contract.json"
    source_queue = read_json(source_queue_path)
    require(gpu_key(source_queue["gpu_uuid"]) == gpu_key(stage["gpu_uuid"])
            and source_queue["gpu_model"] == stage["gpu"] and source_queue["packages"] == stage["packages"]
            and source_queue["frozen_config_sha256"] == sha256_file(CONFIG)
            and source_queue["source_stage_a_queue_sha256"] == sha256_file(args.stage_a / "queue_contract.json")
            and source_queue["test_truth_access_count"] == 0, "V3 source runs cannot be bound to original GPU")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".parity.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        per_seed = {seed: args.output / f"seed_{seed}" for seed in SEEDS}
        plans = [prepare_reference(args, seed, stage, per_seed[seed]) for seed in SEEDS]
        reference_path = args.output / "reference_inputs.json"
        seq._write_json_once(reference_path, {"source_queue_sha256": sha256_file(source_queue_path),
                                             "plans": [plan.source for plan in plans]})
        try:
            with cuda.physical_gpu_lease(args.lease_root, args.gpu) as device_uuid:
                _, packages = legacy.frozen_inputs()
                device = legacy.configure_device()
                cuda.verified_cuda_uuid(device, expected_uuid)
                name = torch.cuda.get_device_name(device)
                capability = list(torch.cuda.get_device_capability(device))
                require(packages == stage["packages"] and name.startswith("NVIDIA A100") and capability == [8, 0],
                        "new environment does not match the frozen scientific software and approved A100 family")
                contract = {
                    "reference_inputs_sha256": sha256_file(reference_path), "config_sha256": parity.CONFIG_SHA256,
                    "program_sha256": sha256_file(Path(__file__)), "v3_config_sha256": sha256_file(CONFIG),
                    "source_queue_sha256": sha256_file(source_queue_path), "original_gpu_uuid": stage["gpu_uuid"],
                    "gpu_uuid": device_uuid, "gpu": name, "device_capability": capability, "packages": packages,
                    "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version(), "seeds": list(SEEDS), "budget": BUDGET,
                }
                seq._write_json_once(args.output / "parity_run_contract.json", contract)
                with legacy.cuda_adapter(device):
                    reports = [replay_seed(plan, per_seed[plan.context.seed], config) for plan in plans]
        except RuntimeError as error:
            if "has an active" not in str(error):
                raise
            print(f"Waiting for exclusive qualification GPU: {error}", flush=True)
            return 75
        status, passed, mean_abs = decide(reports, config)
        final = {**contract, "status": status, "passed_seeds": passed, "parity_refits": len(reports),
                 "newly_revealed_candidate_labels": 0, "test_truth_access_count": 0,
                 "mean_absolute_combined_nrmse_delta": mean_abs,
                 "per_seed_receipts": {str(seed): sha256_file(per_seed[seed] / "seed_parity.json") for seed in SEEDS}}
        seq._write_json_once(args.output / "hardware_parity.json", final)
        print(f"42002 L685 hardware parity {status}; mean absolute refit NRMSE delta={mean_abs:.8f}", flush=True)
        return 0 if status == "PASS" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run-root", "stage-a", "anchor-root", "lease-root", "output"):
        parser.add_argument(f"--{option}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    return qualify(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
