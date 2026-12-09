"""End-to-end residual estimates with disjoint training, stopping and scoring rows."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2 import runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from ..numerical_al_v2_20261127 import run_cuda as cuda
from ..numerical_al_v3_long_horizon_20261129.run_v3 import seal_attempt
from ..numerical_al_v4_method_improvement_20261202.residuals import group_folds, noise_models, probability_metrics

FOLDS = 5
INNER_FOLDS = 8
ENDPOINTS = ("V1", "V2")


@dataclass(frozen=True)
class Fold:
    train: np.ndarray
    stop: np.ndarray
    calibration: np.ndarray
    score: np.ndarray


def split_folds(groups, scheme, seed):
    groups = np.asarray(groups, dtype=str)
    if scheme not in ("row", "compound"):
        raise ValueError(f"Unknown cross-fit scheme: {scheme}")
    units = groups if scheme == "compound" else np.arange(len(groups)).astype(str)
    outer = group_folds(units, folds=FOLDS, seed=seed)
    for number in range(FOLDS):
        score = np.flatnonzero(outer == number)
        rest = np.flatnonzero(outer != number)
        inner = group_folds(units[rest], folds=INNER_FOLDS, seed=seed + number + 1)
        yield Fold(rest[inner >= 2], rest[inner == 0], rest[inner == 1], score)


def run_crossfit(context, labeled, truth, scheme, output, source_digest):
    """Train from the original untrained initialization, never the full-L fit."""
    labeled = np.asarray(labeled)
    truth = np.asarray(truth, dtype=np.float32)
    if truth.shape != (len(labeled), 2) or not np.all(np.isin(labeled, context.outer)):
        raise ValueError("Cross-fitting requires aligned, currently revealed outer-train labels")
    groups = context.data.iloc[labeled].canonical_smiles.to_numpy(dtype=str)
    full_scale = np.array([context.preprocessing["target_scales"][key] for key in ENDPOINTS])
    configuration = context.training_config()
    audit = {
        "context_hash": stable_hash(context.context_contract), "source_receipt_sha256": source_digest,
        "labeled_ids_hash": ids_hash(context.ids(labeled)), "rows": len(labeled), "scheme": scheme,
        "outer_folds": FOLDS, "inner_folds": INNER_FOLDS, "measurement_noise_identified": False,
        "test_truth_access_count": 0, "official_validation_fit_or_tuning_rows": 0,
    }
    output.mkdir(parents=True, exist_ok=True)
    seq._write_json_once(output / "input.json", audit)
    folds, scores = [], []
    oof = np.empty_like(truth, dtype=np.float64)
    for number, fold in enumerate(split_folds(groups, scheme, context.seed)):
        directory = output / f"fold_{number}"
        train, stop, calibration, score = (getattr(fold, name) for name in ("train", "stop", "calibration", "score"))
        scale_mask = np.isin(labeled[train], context.roles["l0"])
        scale_rows = train[scale_mask]
        scale = truth[scale_rows].std(axis=0, ddof=0)
        if len(scale_rows) < 2 or np.any(scale <= 0):
            raise RuntimeError("Insufficient fold training L333 support for endpoint scales")
        preprocessing = {
            **context.preprocessing, "target_scales": dict(zip(ENDPOINTS, scale.astype(float))),
            "target_scale_fit_role": "fold_train_l0", "target_scale_fit_rows": len(scale_rows),
            "target_scale_fit_ids_hash": ids_hash(context.ids(labeled[scale_rows])),
        }
        query = np.r_[calibration, score]
        ids = {role: context.ids(labeled[rows]) for role, rows in (
            ("train", train), ("stop", stop), ("calibration", calibration), ("score", score),
        )}
        binding = {
            **audit, "fold": number, "train_sample_ids": ids["train"], "validation_sample_ids": ids["stop"],
            "role_ids_hashes": {role: ids_hash(values) for role, values in ids.items()},
            "training_context": "outer_fold_train_from_frozen_initialization",
        }
        if cuda.fit_recovery_status(directory) == "partial":
            seal_attempt(directory, output / "attempts", "partial_cross_fit")
        record = runner.fit_from_same_initialization(
            atom_base=context.atom, angle=context.angle, normalization=context.normalization,
            preprocessing=preprocessing, train_indices=labeled[train], train_truth=truth[train],
            validation_indices=labeled[stop], validation_truth=truth[stop], prediction_indices=labeled[query],
            prediction_sample_ids=context.ids(labeled[query]), initialization_seed=seq.initialization_seed(context.seed, 0),
            training_config=configuration, contract=binding, runtime=directory,
        )
        predictions = pd.read_csv(directory / "predictions.csv.gz", dtype={"sample_id": str})
        if predictions.sample_id.tolist() != context.ids(labeled[query]):
            raise RuntimeError("Cross-fit prediction order changed")
        values = predictions[["V1_q50", "V2_q50"]].to_numpy()
        errors = (truth[query] - values) / full_scale
        calibration_errors, heldout = errors[:len(calibration)], errors[len(calibration):]
        oof[score] = heldout
        fold_models, _ = noise_models(calibration_errors, molecule_groups=groups[calibration])
        for variant, noise in fold_models.items():
            likelihood = probability_metrics(heldout, np.broadcast_to(noise, (len(score), 2, 2)))
            scores.append({"variant": variant, "heldout_rows": len(score), "fold": number, **likelihood})
        separation = {
            f"{second}_shared_compounds_with_train": int(len(set(groups[train]) & set(groups[rows])))
            for second, rows in (("stop", stop), ("calibration", calibration), ("score", score))
        }
        receipt = {
            **binding, **separation, "fit": record, "role_rows": {key: len(values) for key, values in ids.items()},
            "timing_sha256": sha256_file(directory / "timing.json"),
        }
        seq._write_json_once(directory / "scope.json", receipt)
        folds.append({"fold": number, "scope_sha256": sha256_file(directory / "scope.json"),
                      "elapsed_seconds": record["training_seconds"]})
        print(json.dumps({"crossfit_fold_sealed": True, "seed": context.seed, "rows": len(labeled),
                          "scheme": scheme, "fold": number, "seconds": record["training_seconds"]}), flush=True)
    noises, covariance = noise_models(oof, molecule_groups=groups)
    residual_path = output / "out_of_fold.csv"
    seq._write_csv_once(residual_path, pd.DataFrame({
        "sample_id": context.ids(labeled), "V1_normalized_residual": oof[:, 0], "V2_normalized_residual": oof[:, 1],
    }))
    report = {**audit, "OOF_csv_sha256": sha256_file(residual_path), "covariance": covariance,
              "noise": {name: matrix.tolist() for name, matrix in noises.items()},
              "folds": folds, "heldout_residual_only_probability": scores}
    seq._write_json_once(output / "crossfit_receipt.json", report)
    return report
