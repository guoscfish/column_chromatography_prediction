"""Diagnose forecast updates on archived, already-observed B32s and pilot refits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.model_misspecification_scientific_al_20261207.scripts.linearization_pilot import contrasts, verified_dev
from research.model_misspecification_scientific_al_20261207.scripts.common_state_proxy import (
    STUDY, batch_update, frozen_l333_bank, frozen_l333_data, ordered_hash, posterior,
)
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore
from src.qgeognn_al.active_learning_v2.sequential_runner import SOURCE_DATA, _partition
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import FEATURE_COLUMNS


REGIONS = ("EA_fraction", "loading_mass", "Volume of loading solvent/ul")


def stats(frame, compare, endpoint, scale):
    prior = frame[f"{endpoint}_baseline_ml"].to_numpy()
    actual = (frame[f"{endpoint}_{compare}_ml"].to_numpy() - prior) / scale
    linear = (frame[f"{endpoint}_linear_ml"].to_numpy() - prior) / scale
    denom = np.linalg.norm(linear) * np.linalg.norm(actual)
    coefficient_denom = np.dot(linear, linear)
    best_scale = float(np.dot(linear, actual) / coefficient_denom) if coefficient_denom else np.nan
    baseline_sign_agreement = sum(np.mean(np.sign(actual) == sign) * np.mean(np.sign(linear) == sign)
                                  for sign in (-1, 0, 1))
    sign_agreement = float(np.mean(np.sign(actual) == np.sign(linear)))
    metrics = {
        "n": len(frame), "comparator": compare, "endpoint": endpoint,
        "actual_update_rms_z": float(np.sqrt(np.mean(actual ** 2))),
        "linear_update_rms_z": float(np.sqrt(np.mean(linear ** 2))),
        "linear_update_error_rms_z": float(np.sqrt(np.mean((actual - linear) ** 2))),
        "direction_cosine": float(np.dot(actual, linear) / denom) if denom else np.nan,
        "sign_agreement": sign_agreement,
        "independent_sign_marginals_agreement": float(baseline_sign_agreement),
        "sign_agreement_above_marginals": float(sign_agreement - baseline_sign_agreement),
        "independent_row_permutation_cosine_mean": float(len(actual) * actual.mean() * linear.mean() / denom)
        if denom else np.nan,
        "posthoc_optimal_scale": best_scale,
        "posthoc_scaled_error_rms_z": float(np.sqrt(np.mean((actual - best_scale * linear) ** 2))),
    }
    truth = frame[f"{endpoint}_truth_ml"].to_numpy()
    for name in ("baseline", "linear", compare):
        metrics[f"{name}_forecast_rmse_ml"] = float(np.sqrt(np.mean((truth - frame[f"{endpoint}_{name}_ml"]) ** 2)))
    return metrics


def archived(output):
    path = STUDY / "results/linearization_dev_updates.csv.gz"
    points = pd.read_csv(path, dtype={"sample_id": str})
    context = ["study", "state", "seed", "budget", "arm"]
    summaries = []
    points = points[~(points.study.eq("Numerical V4") & points.arm.eq("fixed_ivr"))]
    points = points[~(points.study.eq("Task D") & points.seed.eq(6101) & points.arm.eq("A"))]
    for identity, frame in points.groupby(context):
        for endpoint in ("V1", "V2"):
            summaries.append(dict(zip(context, identity, strict=True)) | stats(frame, "full", endpoint, 1.0))
    record = pd.DataFrame(summaries).rename(columns={
        "actual_update_rms_z": "actual_update_rms_ml", "linear_update_rms_z": "linear_update_rms_ml",
        "linear_update_error_rms_z": "linear_update_error_rms_ml",
        "posthoc_scaled_error_rms_z": "posthoc_scaled_error_rms_ml",
    })
    record.to_csv(output / "archived_update_directions.csv", index=False)
    (output / "archived_update_receipt.json").write_text(json.dumps({
        "source_sha256": sha256_file(path), "unique_batch_cases": len(record) // 2,
        "test_truth_access_count": 0, "fit_count": 0, "scale_scope": "posthoc diagnostic",
    }, indent=2) + "\n")


def pilot_case(directory, prior_root, later_source):
    identity = json.loads((directory / "result.json").read_text())
    budget, arm = identity["budget"], identity["arm"]
    path = directory / "development_predictions.npz"
    if identity["test_truth_access_count"] or sha256_file(path) != identity["prediction_sha256"]:
        raise ValueError(f"Unbound pilot result: {path}")
    with np.load(path, allow_pickle=False) as file:
        data = {key: file[key] for key in file.files}
    partition = _partition(157)
    official_dev = partition.loc[partition.role.eq("validation"), "canonical_index"].to_numpy()
    idx = data["indices"]
    if not np.array_equal(idx, official_dev):
        raise ValueError("Pilot validation indices differ")
    dev = verified_dev(prior_root / "seed_157.npz", identity["base_sha256"])
    if not np.array_equal(dev["indices"][:len(idx)], idx):
        raise ValueError("Development Jacobian order differs")
    if budget == 333:
        labeled, pool = frozen_l333_data()[157]
        bank, receipt = frozen_l333_bank(157)
        if (receipt["checkpoint_sha256"] != identity["base_sha256"]
                or ordered_hash(partition.sample_id.iloc[labeled]) != receipt["ordered_labeled_ids_sha256"]
                or ordered_hash(partition.sample_id.iloc[pool]) != receipt["ordered_pool_ids_sha256"]):
            raise ValueError("L333 outer-train gradient bank scope differs")
        source = pd.read_csv(STUDY / "results/linearization_batch_residuals.csv", dtype={"sample_id": str})
        source = source.loc[source.seed.eq(157) & source.arm.eq(arm) & source.study.eq("Numerical V4")]
        source = source.set_index("sample_id")
        initial = source.loc[identity["selected_ids"], ["V1_before_ml", "V2_before_ml"]].to_numpy()
    else:
        scope = json.loads((later_source / "fit_receipt.json").read_text())
        paths = [later_source / f"{key}_indices.npy" for key in ("labeled", "unlabeled")]
        if (scope["test_truth_access_count"] or scope["fit"]["checkpoint_sha256"] != identity["base_sha256"]
                or any(sha256_file(path) != scope["files"][path.name] for path in paths)):
            raise ValueError("L525 ordered supports differ from the original fit receipt")
        labeled, pool = (np.load(path, allow_pickle=False) for path in paths)
        if not np.array_equal(dev["indices"][len(idx):], np.r_[labeled, pool]):
            raise ValueError("Late gradient bank differs from reconstructed ordered L/U")
        loc = {int(index): i for i, index in enumerate(dev["indices"])}
        initial = dev["q50"][[loc[int(index)] for index in data["batch"]]]
        bank = dev["gradient"][len(idx):]
    ids = partition.sample_id.iloc[data["batch"]].tolist()
    if ids != identity["selected_ids"] or len(labeled) != budget or len(set(ids)) != 32:
        raise ValueError("Recorded B32 identity differs")
    store = RestrictedLabelStore(SOURCE_DATA, partition)
    dev_ids = partition.sample_id.iloc[idx].tolist()
    truth = store.reveal(dev_ids, "initial_fit")
    store.freeze_acquisitions(ids)
    residual = (store.reveal(ids, "after_acquisition_fit") - initial) / dev["scales"]
    positions = {int(index): position for position, index in enumerate(pool, start=len(labeled))}
    batch = bank[[positions[int(index)] for index in data["batch"]]]
    base = data["baseline"][:, (1, 4)]
    target = dev["gradient"][:len(idx)]
    factor = posterior(bank, len(labeled))
    _, gain_u, _ = batch_update(factor, batch, bank[len(labeled):])
    _, gain_dev, update = batch_update(factor, batch, target, residual)
    predictions = {method: data[method][:, (1, 4)] for method in ("warm", "same_L", "full")}
    predictions["linear"] = base + update * dev["scales"]
    rows = pd.DataFrame({"sample_id": dev_ids, "budget": budget, "arm": arm})
    for j, endpoint in enumerate(("V1", "V2")):
        rows[f"{endpoint}_truth_ml"] = truth[:, j]
        rows[f"{endpoint}_baseline_ml"] = base[:, j]
        for method, forecast in predictions.items():
            rows[f"{endpoint}_{method}_ml"] = forecast[:, j]
    report = {
        "budget": budget, "arm": arm, "proxy_current_u_gain": gain_u, "proxy_development_gain": gain_dev,
        "a_vs_b_update_rms_z": float(np.sqrt(np.mean(((predictions["linear"] - predictions["warm"]) / dev["scales"]) ** 2))),
        "a_vs_c_update_rms_z": float(np.sqrt(np.mean(((predictions["linear"] - predictions["full"]) / dev["scales"]) ** 2))),
        "zero_vs_b_update_rms_z": identity["warm_change_nrmse"],
        "zero_vs_c_update_rms_z": identity["full_change_nrmse"],
        "same_l_update_rms_z": identity["same_L_change_nrmse"],
        "warm_vs_full_update_rms_z": identity["warm_full_update_disagreement_nrmse"],
        "a_vs_control_corrected_b_update_rms_z": float(np.sqrt(np.mean(
            (((predictions["linear"] - base) - (predictions["warm"] - predictions["same_L"])) / dev["scales"]) ** 2
        ))),
    }
    for name, values in (("baseline", base), *predictions.items()):
        report[f"{name}_development_nrmse"] = float(np.sqrt(np.mean(((values - truth) / dev["scales"]) ** 2)))
    return rows, report, dev["scales"]


def analyze_pilot(root, early, late, late_source, output):
    covariates = pd.read_csv(SOURCE_DATA, usecols=list(FEATURE_COLUMNS),
                             dtype={"sample_id": str})
    parts = covariates["PE/EA"].str.split("/", expand=True).apply(pd.to_numeric, errors="coerce")
    covariates["EA_fraction"] = pd.cut(parts[1] / (parts[0] + parts[1]), [-1, .05, .20, 1])
    covariates["loading_mass"] = pd.cut(covariates["V/ul"] * covariates["Density g/ml"], [-1, 100, 200, np.inf])
    points, outcomes, diagnostics, regions, pairs = [], [], [], [], []
    for budget, arms in ((333, ("current_ivr", "purellm_replay")), (525, ("handoff_ivr", "historical_replay"))):
        for arm in arms:
            directory = root / f"L{budget}" / arm
            if not (directory / "result.json").is_file():
                continue
            rows, summary, scales = pilot_case(directory, early if budget == 333 else late, late_source)
            points.append(rows)
            outcomes.append(summary)
            detail = rows.merge(covariates, on="sample_id", validate="one_to_one")
            dev_indices = covariates.reset_index().set_index("sample_id").loc[rows.sample_id, "index"].to_numpy()
            for comparator in ("warm", "full"):
                arrays = [rows[[f"{endpoint}_{field}_ml" for endpoint in ("V1", "V2")]].to_numpy()
                          for field in ("truth", "baseline", "linear", comparator)]
                pairs.extend(contrasts(covariates, dev_indices, *arrays,
                                       {"budget": budget, "arm": arm, "comparator": comparator}))
            for endpoint, scale in zip(("V1", "V2"), scales, strict=True):
                for comparator in ("warm", "full"):
                    diagnostics.append({"budget": budget, "arm": arm} | stats(rows, comparator, endpoint, scale))
                    for axis in REGIONS:
                        for name, sub in detail.groupby(axis, observed=True):
                            row = {"budget": budget, "arm": arm, "axis": axis, "region": name}
                            regions.append(row | stats(sub, comparator, endpoint, scale))
    if not points:
        raise RuntimeError("No sealed pilot prediction bundles")
    predictions = pd.concat(points, ignore_index=True).drop(columns=["V1_truth_ml", "V2_truth_ml"])
    pair_rows = pd.DataFrame(pairs)
    if len(pair_rows):
        for name in ("baseline", "frozen_linear", "full_retrain"):
            error = pair_rows[f"{name}_contrast_ml"] - pair_rows["observed_contrast_ml"]
            pair_rows[f"{name}_contrast_abs_error_ml"] = error.abs()
        pair_rows = pair_rows.drop(columns=["observed_contrast_ml"])
    pair_rows = pair_rows.rename(columns={
        "full_retrain_contrast_ml": "comparator_contrast_ml",
        "full_retrain_contrast_delta_ml": "comparator_contrast_delta_ml",
        "full_retrain_contrast_abs_error_ml": "comparator_contrast_abs_error_ml",
    })
    for filename, values in {
        "pilot_development_predictions.csv.gz": predictions,
        "pilot_comparisons.csv": pd.DataFrame(outcomes),
        "pilot_update_directions.csv": pd.DataFrame(diagnostics),
        "pilot_update_regions.csv": pd.DataFrame(regions),
        "pilot_strict_contrast_updates.csv": pair_rows,
    }.items():
        compression = {"method": "gzip", "mtime": 0} if filename.endswith(".gz") else None
        values.to_csv(output / filename, index=False, compression=compression)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "early-dev", "late-dev", "late-source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=name == "output")
    args = parser.parse_args()
    if args.pilot and not all((args.early_dev, args.late_dev, args.late_source)):
        parser.error("Pilot comparison requires both gradient inputs and the L525 source directory")
    args.output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(2):
        archived(args.output)
        if args.pilot:
            analyze_pilot(args.pilot, args.early_dev, args.late_dev, args.late_source, args.output)


if __name__ == "__main__":
    main()
