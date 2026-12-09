"""Compare teacher mean blends on past N0 acquisitions with strictly rolling fitting."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file

from .online_teacher import design_matrix, ridge_coefficients
from .prequential_qualification import OUTPUT as FEEDBACK_ROOT, SEEDS, a

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results/followup_teacher_calibration"
CONFIG_PATH = HERE / "FOLLOWUP_FROZEN_CONFIG.json"


def rolling_teacher_weight(past):
    if not past:
        return np.zeros(2)
    gaps, errors = (np.vstack(chunks) for chunks in zip(*past, strict=True))
    denom = np.einsum("ne,ne->e", gaps, gaps)
    coefficient = np.divide((gaps * errors).sum(axis=0), denom, out=np.zeros(2), where=denom > 0)
    return np.clip(coefficient, 0, 1)


def measure_risk(samples):
    rows = []
    for name, indices in (("all", samples.index), ("last_three", samples.index[samples["budget"].ge(429)])):
        data = samples.loc[indices]
        for seed, group in data.groupby("seed"):
            for prediction in ("qgeognn", "ridge_teacher", "fixed_half", "rolling_endpoints"):
                normalized_error = ((group[f"{prediction}_V1_error"].to_numpy() / group["V1_scale"]) ** 2 +
                                    (group[f"{prediction}_V2_error"].to_numpy() / group["V2_scale"]) ** 2) / 2
                rows.append({"window": name, "seed": seed, "forecast": prediction, "rows": len(group),
                             "nrmse": float(np.sqrt(np.mean(normalized_error)))})
    return pd.DataFrame(rows)


def main():
    started = time.perf_counter()
    config = a.seq._json(CONFIG_PATH)
    source = FEEDBACK_ROOT / "feedback.csv"
    receipt = a.seq._json(FEEDBACK_ROOT / "receipt.json")
    source_sha = sha256_file(source)
    if source_sha != config["scenario"]["feedback_sha256"]:
        raise RuntimeError("Previous prequential file does not match the experimental contract")
    lineage = {(int(row["seed"]), int(row["preselection_budget"])): row for row in receipt["historical_feedback"]}
    features = a.seq.load_features(a.seq.SOURCE_DATA).set_index("sample_id")
    feedback = pd.read_csv(source)
    result, trajectory = [], []
    with threadpool_limits(2):
        for seed in SEEDS:
            partition = a.seq._partition(seed)
            store = RestrictedLabelStore(a.seq.SOURCE_DATA, partition)
            labeled = partition.loc[partition.role.eq("l0"), "sample_id"].tolist()
            pool = partition.loc[partition.role.eq("u0"), "sample_id"].tolist()
            running_truth = store.reveal(labeled, "initial_fit")
            scale = running_truth.std(axis=0)
            ordered = labeled + pool
            design = pd.DataFrame(design_matrix(features.loc[ordered]), index=ordered)
            past = []
            for origin, group in feedback.loc[feedback.seed.eq(seed)].groupby("preselection_budget"):
                round_number = (origin - 333) // 32
                root = a.V4 / "phase_A/rounds" / f"common-current_ivr-{seed}" / f"round_{round_number:02d}"
                expected = lineage[(seed, origin)]
                fit, selected, reveal = (a.seq._json(root / f"{k}_receipt.json") for k in ("fit", "selection", "reveal"))
                ids = group.sample_id.tolist()
                if (len(labeled) != origin or len(ids) != 32 or not set(ids).issubset(pool) or set(labeled) & set(ids)
                        or ids != selected["outgoing_ids"] or not reveal["label_access"]["acquisitions_frozen"]
                        or reveal["selected_ids_ordered_hash"] != stable_hash(ids)
                        or reveal["label_access"]["requested_ids_hash"] != ids_hash(ids)
                        or any(expected[f"{key}_sha256"] != sha256_file(root / name) for key, name in (
                            ("fit", "fit_receipt.json"), ("selection", "selection_receipt.json"), ("reveal", "reveal_receipt.json"),
                        )) or fit["labeled_ids_hash"] != stable_hash(labeled)):
                    raise RuntimeError("Chronological source is not bound to prior labeled rows")
                teacher = design.loc[ids].to_numpy() @ ridge_coefficients(design.loc[labeled].to_numpy(), running_truth)
                coefficient = rolling_teacher_weight(past)
                store.freeze_acquisitions(ids)
                actual = store.reveal(ids, "after_acquisition_fit")
                predictor_error = group[["V1_q50_residual_l333_sd", "V2_q50_residual_l333_sd"]].to_numpy() * scale
                baseline = actual - predictor_error
                gap = teacher - baseline
                guesses = {"qgeognn": baseline, "ridge_teacher": teacher,
                           "fixed_half": baseline + 0.5 * gap, "rolling_endpoints": baseline + coefficient * gap}
                trajectory.append({"seed": seed, "budget": origin, "train_labels": len(labeled),
                                   "past_prequential_rows": 32 * len(past), "V1_teacher_weight": coefficient[0],
                                   "V2_teacher_weight": coefficient[1]})
                for row, item in enumerate(ids):
                    ranks = {f"{method}_{end}_error": float(actual[row, axis] - value[row, axis])
                             for method, value in guesses.items() for axis, end in enumerate(("V1", "V2"))}
                    result.append({"seed": seed, "budget": origin, "sample_id": item, "V1_scale": scale[0],
                                   "V2_scale": scale[1], **ranks})
                past.append((gap, predictor_error))
                labeled.extend(ids)
                running_truth = np.vstack((running_truth, actual))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    samples = pd.DataFrame(result)
    summary = measure_risk(samples)
    samples.to_csv(OUTPUT / "forecast_errors.csv", index=False)
    pd.DataFrame(trajectory).to_csv(OUTPUT / "prior_teacher_weights.csv", index=False)
    summary.to_csv(OUTPUT / "per_seed_risk.csv", index=False)
    a.seq._write_json_once(OUTPUT / "receipt.json", {
        "feedback_sha256": source_sha, "rows": len(result), "auxiliary_ridge_fits": len(trajectory),
        "test_labels_accessed": 0, "development_labels_accessed": 0, "new_label_reveals": 0,
        "wall_seconds": time.perf_counter() - started,
        "historical_policy": "all observations originally selected by N0; only prior active L fitted the teacher",
        "rolling_blend": "two endpoint weights fit on this seed's earlier prequential errors only, constrained to [0,1]",
    })
    print(summary.pivot(index=["window", "seed"], columns="forecast", values="nrmse").round(5).to_string())


if __name__ == "__main__":
    main()
