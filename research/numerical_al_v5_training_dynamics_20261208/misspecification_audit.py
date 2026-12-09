"""Offline signed risk changes from already revealed V4 batches and archived development predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "research/model_misspecification_scientific_al_20261207/results"
COVARIATES = ROOT / "experiments/e0_4g_baseline/canonical_4g.csv"
ARMS = ("current_ivr", "core_set", "facility_fixed", "purellm_replay")
SEEDS = (157, 887, 2357, 6101, 12203)
BINDING = ["seed", "arm", "checkpoint_sha256", "outcome_checkpoint_sha256"]
REGION_FIELDS = ["EA_fraction", "loading_mass", "Volume of loading solvent/ul"]
PREDICTION_RESOLUTION = 1e-3
SIGN_TOLERANCE = 1e-8


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def frozen_v4(path, keys=("study", "state")):
    result = pd.read_csv(path)
    return result[result[keys[0]].eq("Numerical V4") & result[keys[1]].eq("L333 common")
                  & result.arm.isin(ARMS)].copy()


def terms(data, r, updates):
    """Positive gain is a signed decrease of squared error."""
    for name, update in updates.items():
        data[f"{name}_update_ml"] = update
        data[f"{name}_align"] = 2 * r * update
        data[f"{name}_penalty"] = update**2
        data[f"{name}_gain"] = data[f"{name}_align"] - data[f"{name}_penalty"]
        if not np.allclose(data[f"{name}_gain"], r**2 - (r - update)**2,
                           atol=1e-9, rtol=1e-11):
            raise FloatingPointError("Risk decomposition disagrees with squared-error difference")
    return data


def signs(table, pair=False):
    states = {}
    for name in ("linear", "cold"):
        gain = table[f"{name}_gain"]
        direction = np.where(gain > SIGN_TOLERANCE, 1, np.where(gain < -SIGN_TOLERANCE, -1, 0))
        if pair:
            direction = np.where(table[f"{name}_update_ml"].abs() <= PREDICTION_RESOLUTION, 0, direction)
        states[name] = direction
    table["linear_sign"] = states["linear"]
    table["cold_sign"] = states["cold"]
    table["false_improvement"] = (states["linear"] == 1) & (states["cold"] == -1)
    table["missed_improvement"] = (states["linear"] == -1) & (states["cold"] == 1)
    table["both_improve"] = (states["linear"] == 1) & (states["cold"] == 1)
    table["both_worsen"] = (states["linear"] == -1) & (states["cold"] == -1)
    table["contains_neutral"] = (states["linear"] == 0) | (states["cold"] == 0)
    for name in ("linear", "cold"):
        worse = states[name] == -1
        table[f"{name}_overshoot"] = worse & (table[f"{name}_align"] > 0)
        table[f"{name}_anti_aligned"] = worse & (table[f"{name}_align"] <= 0)
    return table


def restrict_and_check(frame, cases):
    matches = frame[BINDING].drop_duplicates().merge(cases[BINDING], on=BINDING, validate="1:1")
    if len(matches) != len(cases) or len(matches) != len(frame[BINDING].drop_duplicates()):
        raise ValueError("Inconsistent historical case binding")


def contrasts(pairs, cases):
    restrict_and_check(pairs, cases)
    keys = BINDING + ["axis", "endpoint", "left_ids", "right_ids"]
    if pairs.duplicated(keys).any():
        raise ValueError("Duplicate strict pair within historical fit")
    residual = pairs.observed_contrast_ml - pairs.baseline_contrast_ml
    linear = pairs.frozen_linear_contrast_ml - pairs.baseline_contrast_ml
    cold = pairs.full_retrain_contrast_ml - pairs.baseline_contrast_ml
    if not np.allclose(linear, pairs.frozen_linear_contrast_delta_ml, atol=1e-5):
        raise ValueError("Unexpected archived linear difference")
    if not np.allclose(cold, pairs.full_retrain_contrast_delta_ml, atol=1e-5):
        raise ValueError("Unexpected archived retrain difference")
    pairs["baseline_residual_ml"] = residual
    return signs(terms(pairs, residual, {"linear": linear, "cold": cold}), pair=True)


def region_table(points, cases, prior):
    restrict_and_check(points, cases)
    if not points.groupby(BINDING).size().eq(416).all() or points.duplicated(BINDING + ["sample_id"]).any():
        raise ValueError("Expected 416 aligned development points per fit")
    features = pd.read_csv(
        COVARIATES, usecols=["sample_id", "PE/EA", "V/ul", "Density g/ml", "Volume of loading solvent/ul"],
    )
    ratio = features["PE/EA"].str.split("/", expand=True).astype(float)
    features["EA_fraction"] = pd.cut(ratio[1] / ratio.sum(axis=1), [-1, .05, .20, 1],
                                     labels=["EA ≤5%", "EA >5–20%", "EA >20%"])
    features["loading_mass"] = pd.cut(features["V/ul"] * features["Density g/ml"], [-1, 100, 200, np.inf],
                                       labels=["mass ≤100 mg", "mass >100–200 mg", "mass >200 mg"])
    joined = points.merge(features[["sample_id", *REGION_FIELDS]], on="sample_id", validate="m:1")
    if len(joined) != len(points):
        raise ValueError("Missing archived development covariates")
    summaries = []
    for endpoint in ("V1", "V2"):
        residual = joined[f"{endpoint}_truth_ml"] - joined[f"{endpoint}_baseline_ml"]
        updates = {n: joined[f"{endpoint}_{var}_ml"] - joined[f"{endpoint}_baseline_ml"]
                   for n, var in (("linear", "linear"), ("cold", "full"))}
        part = terms(joined[BINDING + REGION_FIELDS].copy(), residual, updates)
        for field in REGION_FIELDS:
            subset = part.dropna(subset=[field]).groupby(BINDING + [field], observed=True)
            mean = subset[["linear_align", "linear_penalty", "linear_gain", "cold_align", "cold_penalty",
                           "cold_gain"]].mean().reset_index().rename(columns={field: "region"})
            mean["region"] = mean.region.astype(str)
            mean["observations"] = subset.size().to_numpy()
            mean["region_axis"], mean["endpoint"] = field, endpoint
            summaries.append(mean)
    result = pd.concat(summaries, ignore_index=True)
    keys = ["seed", "arm", "region_axis", "region", "endpoint"]
    compare = result.merge(prior, on=keys, validate="1:1")
    if len(compare) != len(prior) or len(compare) != len(result) or not (
        compare.observations == compare.development_rows
    ).all():
        raise ValueError("Prior regional support mismatch")
    for current, archived in (("linear_gain", "linear_rmse_gain_ml"), ("cold_gain", "full_rmse_gain_ml")):
        squared_after = compare.rmse_before_ml**2 - compare[current]
        observed = compare.rmse_before_ml - np.sqrt(np.maximum(0, squared_after))
        if not np.allclose(observed, compare[archived], atol=1e-4, rtol=1e-9):
            raise ValueError(f"Prior {current} regional RMSE gains disagree")
    return signs(result)


def summary(data, keys):
    columns = ["linear_align", "linear_penalty", "linear_gain", "cold_align", "cold_penalty", "cold_gain"]
    indicators = ["false_improvement", "missed_improvement", "both_improve", "both_worsen", "contains_neutral",
                  "linear_overshoot", "linear_anti_aligned", "cold_overshoot", "cold_anti_aligned"]
    grouped = data.groupby(keys, observed=True)
    return grouped[columns].mean().join(grouped[indicators].sum()).join(grouped.size().rename("n")).reset_index()


def figure(pairs, dest):
    ea = pairs[pairs.axis.eq("EA_fraction")]
    counts = summary(ea, ["endpoint"]).set_index("endpoint")
    font = 9
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    order = [(endpoint, name) for endpoint in ("V1", "V2") for name in ("linear", "cold")]
    a.bar(np.arange(4)-.17, [counts.loc[e, f"{m}_align"] for e,m in order], .34, color="#28768c",
          label="Alignment")
    a.bar(np.arange(4)+.17, [-counts.loc[e, f"{m}_penalty"] for e,m in order], .34, color="#ba6550",
          label="Update penalty")
    for i, (e, m) in enumerate(order):
        a.scatter(i, counts.loc[e, f"{m}_gain"], color="#1c1c1c", s=18, zorder=5,
                  label="Net gain" if i == 0 else None)
    a.set_xticks(range(4), ["V1\nLinear", "V1\nCold", "V2\nLinear", "V2\nCold"])
    a.set_ylabel("Mean signed PE/EA gain (mL²)")
    a.axhline(0, color="#777777", lw=.65)
    a.legend(frameon=False, fontsize=font)
    b.bar(np.arange(2)-.17, 100 * counts.false_improvement / counts.n, .34, color="#b85543",
          label="Linear improves, cold worsens")
    b.bar(np.arange(2)+.17, 100 * counts.missed_improvement / counts.n, .34, color="#267d6a",
          label="Linear worsens, cold improves")
    b.set_xticks(range(2), ["V1", "V2"])
    b.set_ylabel("Share of PE/EA contrast cases (%)")
    b.set_ylim(0, 40)
    b.legend(frameon=False, fontsize=font)
    fig.suptitle("Archived V4 · strict PE/EA contrasts after identical B32")
    fig.savefig(dest, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    filenames = ("linearization_summary.csv", "linearization_strict_pairs.csv.gz",
                 "linearization_dev_updates.csv.gz", "linearization_development_regions.csv")
    inputs = [ARCHIVE / name for name in filenames]
    cases, raw_pairs, points, prior_regions = (frozen_v4(path) for path in inputs)
    if set(zip(cases.seed, cases.arm)) != {(s, a) for s in SEEDS for a in ARMS} or len(cases) != 20:
        raise ValueError("Wrong V4 case count")
    if cases.duplicated(["seed", "batch_ordered_hash"]).any() or not cases.groupby("seed").checkpoint_sha256.nunique().eq(1).all():
        raise ValueError("Not 20 distinct batches on common per-seed model states")
    pairs = contrasts(raw_pairs, cases)
    regions = region_table(points, cases, prior_regions)
    tables = {"strict_pairs.csv.gz": pairs, "pair_axis_endpoint_summary.csv": summary(pairs, ["axis", "endpoint"]),
              "pair_seed_arm_summary.csv": summary(pairs, ["seed", "arm", "axis", "endpoint"]),
              "regional_decomposition.csv": regions,
              "regional_axis_endpoint_summary.csv": summary(regions, ["region_axis", "endpoint"])}
    for name, table in tables.items():
        table.to_csv(args.output / name, index=False)
    path = args.output / "signed_pe_ea_risk.png"
    figure(pairs, path)
    receipt = {
        "case_count": len(cases), "strict_contrast_endpoint_count": len(pairs), "regional_count": len(regions),
        "archived_development_labels": True, "new_dialog_or_labels_revealed": 0, "new_fits": 0,
        "new_sealed_test_label_reads": 0, "cpu_wall_seconds": time.perf_counter() - start,
        "pair_update_neutral_tolerance_ml": PREDICTION_RESOLUTION, "gain_neutral_tolerance_ml2": SIGN_TOLERANCE,
        "input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in inputs},
        "output_sha256": {p: sha(args.output / p) for p in [*tables, path.name]},
    }
    (args.output / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
