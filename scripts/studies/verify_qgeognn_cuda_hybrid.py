"""Qualify Hybrid32 on complete L333 CUDA runs with frozen-checkpoint replay."""

from __future__ import annotations

import argparse
from io import StringIO
import json
from pathlib import Path

from scripts.studies.run_qgeognn_cuda_three_methods import (
    PREREGISTRATION_COMMIT,
    configure_device,
    cuda_adapter,
    frozen_inputs,
)

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2 import coverage, runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.active_learning_v2.sequential_acquisition import acquire_sequential_batch
from src.qgeognn_al.training.predictor import atomic_json


def check_round(directory, seed=None):
    contract = seq._json(directory.parents[2] / "run_contract.json")
    if (
        contract["kind"] != "isolated_cuda_qualification" or contract["method"] != "hybrid"
        or (seed is not None and contract["outer_seed"] != seed)
        or not contract["deterministic_algorithms"] or contract["float32_precision"] != "ieee"
    ):
        raise RuntimeError("expected an isolated deterministically trained Hybrid32 qualification run")
    receipt = seq._json(directory / "contract.json")
    seq._verify_round_artifacts(directory, receipt)
    if receipt["input"]["round"] != 0 or receipt["input"]["active_label_count"] != 333:
        raise RuntimeError("expected an actual full first-round acquisition on common L333")
    acquired = seq._json(directory / "acquisition_artifacts/contract.json")
    if acquired["metadata"]["definition"] != "current_K3_q50_top25_then_current_V2_latent_farthest_first":
        raise RuntimeError("qualification selected a different Hybrid implementation")
    return contract


def fit_directories(directory):
    return [directory / "model", *(
        directory / "acquisition_artifacts" / f"ensemble_member_{member}" for member in (1, 2)
    )]


def read_selected(directory):
    return pd.read_csv(directory / "acquisition_artifacts/selected_next_batch.csv").sample_id.astype(str).tolist()


def compare_training(first, second):
    outcomes = []
    for member, (a, b) in enumerate(zip(fit_directories(first), fit_directories(second), strict=True)):
        audit_a, audit_b = seq._json(a / "fit_audit.json"), seq._json(b / "fit_audit.json")
        config_a = pd.read_csv(a / "history.csv")
        config_b = pd.read_csv(b / "history.csv")
        matched_train_inputs = all(audit_a[key] == audit_b[key] for key in (
            "fit_contract_hash", "initialization_seed", "initialization_hash", "train_ids_hash", "validation_ids_hash",
        ))
        if not matched_train_inputs:
            raise RuntimeError(f"independent runs disagree on the frozen member {member} training inputs")
        equal_epochs = len(config_a) == len(config_b)
        maximum_delta = (
            float(np.abs(config_a.validation_selection_score - config_b.validation_selection_score).max())
            if equal_epochs else None
        )
        outcomes.append({
            "member": member,
            "matched_train_inputs": matched_train_inputs,
            "epochs": [audit_a["epochs_run"], audit_b["epochs_run"]],
            "best_epoch": [audit_a["best_epoch"], audit_b["best_epoch"]],
            "checkpoint_state_hash_equal": audit_a["checkpoint_state_hash"] == audit_b["checkpoint_state_hash"],
            "validation_nrmse": [
                audit_a["best_validation_combined_normalized_rmse"],
                audit_b["best_validation_combined_normalized_rmse"],
            ],
            "max_epochwise_validation_nrmse_difference": maximum_delta,
        })
    ids_a, ids_b = read_selected(first), read_selected(second)
    return {
        "members": outcomes,
        "selected_order_equal": ids_a == ids_b,
        "selected_overlap": len(set(ids_a) & set(ids_b)),
    }


def replay(directory, scratch, seed):
    frozen_inputs()
    device = configure_device()
    context = seq.SequentialSeedContext(seed, seq._partition(seed), scratch, PREREGISTRATION_COMMIT)
    labeled = np.load(directory / "labeled_indices.npy", allow_pickle=False)
    pool = np.load(directory / "unlabeled_indices.npy", allow_pickle=False)
    np.testing.assert_array_equal(labeled, context.roles["l0"])
    np.testing.assert_array_equal(pool, context.roles["u0"])
    scales = tuple(context.preprocessing["target_scales"][key] for key in ("V1", "V2"))
    artifacts = directory / "acquisition_artifacts"
    frozen_shortlist = pd.read_csv(artifacts / "shortlist.csv")
    frozen_selected = read_selected(directory)
    feature_path = artifacts / "current_representations.npz"
    with np.load(feature_path, allow_pickle=False) as frozen_features:
        np.testing.assert_array_equal(frozen_features["canonical_indices"], np.r_[labeled, pool])
        frozen_latent = frozen_features["features"]

    records = []
    scores = []
    with cuda_adapter(device):
        models = [seq.load_predictor_checkpoint(item / "best.pt") for item in fit_directories(directory)]
        for repeat in range(2):
            latent = coverage.extract_representations(models[0], context.atom, context.angle, np.r_[labeled, pool])
            np.testing.assert_allclose(latent, frozen_latent, rtol=3e-6, atol=3e-6)
            predictions = []
            aux_errors = []
            for member, (model, fit) in enumerate(zip(models, fit_directories(directory), strict=True)):
                raw, order = runner.predict_outputs(model, context.atom, context.angle, pool)
                np.testing.assert_array_equal(order, pool)
                if member:
                    table = pd.read_csv(fit / "predictions.csv.gz")
                    saved = table.drop(columns="sample_id").to_numpy(float)
                    if table.sample_id.astype(str).tolist() != context.ids(pool):
                        raise RuntimeError("frozen Hybrid32 member output has incorrect U0 ordering")
                    np.testing.assert_allclose(raw, saved, atol=3e-6, rtol=3e-6)
                    aux_errors.append(float(np.abs(raw - saved).max()))
                    # Match the stored float64 CSV round-trip in native Hybrid32.
                    csv = pd.DataFrame(raw.astype(float)).to_csv(index=False)
                    raw = pd.read_csv(StringIO(csv)).to_numpy(float)
                predictions.append(raw)
            result = acquire_sequential_batch(
                method="hybrid", labeled_count=len(labeled), representations=latent,
                ensemble_predictions=np.stack(predictions), scales=scales,
            )
            ids = context.ids(pool[result["selected_pool_positions"]])
            shortlist = context.ids(pool[result["shortlist_pool_positions"]])
            np.testing.assert_array_equal(ids, frozen_selected)
            np.testing.assert_array_equal(shortlist, frozen_shortlist.sample_id.astype(str).tolist())
            scores.append(result["uncertainty_scores"])
            records.append({
                "repeat": repeat + 1,
                "selected_ids_hash": stable_hash(ids),
                "shortlist_ids_hash": stable_hash(shortlist),
                "max_replayed_latent_difference": float(np.abs(latent - frozen_latent).max()),
                "max_replayed_member_1_2_prediction_abs_difference": aux_errors,
            })
    np.testing.assert_array_equal(scores[0], scores[1])
    return {"matched_original_ordered_selected_and_shortlist": True, "repeats": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True, type=Path, help="first isolated run root")
    parser.add_argument("--second", type=Path, help="independent same-seed isolated run root")
    parser.add_argument("--output", required=True, type=Path, help="new JSON report file")
    parser.add_argument("--compare-only", action="store_true", help="compare training without CUDA replay")
    args = parser.parse_args()
    if args.compare_only and not args.second:
        parser.error("--compare-only requires two independent runs")
    if args.output.exists():
        parser.error("--output must be new")
    first = args.first / "rounds/hybrid/round_00"
    contract = check_round(first)
    seed = contract["outer_seed"]
    summary = {"seed": seed, "first": str(args.first)}
    if args.second:
        second = args.second / "rounds/hybrid/round_00"
        second_contract = check_round(second, seed)
        same = ("training", "canonical_source_sha256", "canonical_graph_cache_sha256", "cuda",
                "cudnn", "device_name", "packages", "code_and_config_sha256")
        if any(contract[key] != second_contract[key] for key in same):
            raise RuntimeError("same-seed runs were not computed in the same CUDA environment")
        summary["second"] = str(args.second)
        summary["independent_training"] = compare_training(first, second)
    if not args.compare_only:
        summary["fixed_checkpoint_replay"] = replay(
            first, args.output.parent / (args.output.stem + "_context"), seed,
        )
    atomic_json(args.output, summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
