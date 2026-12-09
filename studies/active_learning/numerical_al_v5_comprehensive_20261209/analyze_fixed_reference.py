"""Evaluate completed Task C pairs without altering any run or accessing sealed test labels."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.resources import SOURCE_DATA
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import FEATURE_COLUMNS, validation_response
from studies.active_learning.numerical_al_v3_long_horizon_20261129.admission import formal_partition
from studies.active_learning.numerical_al_v3_long_horizon_20261129.phase_integrity import checked_array

from .run_fixed_reference import METHODS, WINDOWS, budget_round

THRESHOLDS = (0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.33, 0.3)
FULL_SEGMENTS = ((333, 525), (525, 813), (813, 1005), (333, 1005), (1005, 1485), (1229, 1485), (333, 1485))
METRIC = "combined_normalized_rmse"


def read(path):
    return json.loads(path.read_text())


def aggregate(raw, segments):
    paired = []
    for seed, frame in raw.groupby("seed"):
        scores = frame.pivot(index="budget", columns="method", values=METRIC).reindex(columns=METHODS)
        for first, last in segments:
            values = scores.reindex(range(first, last + 1, 32))
            if values.isna().any().any():
                continue
            aulc = np.trapezoid(values, x=values.index, axis=0) / (last - first)
            end = values.iloc[-1]
            paired.append({"seed": seed, "start": first, "end": last,
                           "current_aulc": aulc[0], "fixed_aulc": aulc[1],
                           "fixed_minus_current_aulc": aulc[1] - aulc[0],
                           "current_endpoint_nrmse": end["current_ivr"], "fixed_endpoint_nrmse": end["fixed_ivr"],
                           "fixed_minus_current_endpoint_nrmse": end["fixed_ivr"] - end["current_ivr"]})
    pairs = pd.DataFrame(paired)
    summaries = []
    for (first, last), rows in pairs.groupby(["start", "end"]):
        differences = rows.fixed_minus_current_aulc.to_numpy()
        indices = np.asarray(list(product(range(len(rows)), repeat=len(rows))))
        lower, upper = np.quantile(differences[indices].mean(axis=1), [0.025, 0.975])
        summaries.append({"start": first, "end": last, "paired_seeds": len(rows),
                          "mean_fixed_minus_current_aulc": differences.mean(),
                          "fixed_aulc_improved_seeds": int((differences < 0).sum()),
                          "bootstrap_p025": lower, "bootstrap_p975": upper,
                          "mean_fixed_minus_current_endpoint_nrmse": rows.fixed_minus_current_endpoint_nrmse.mean()})
    return pairs, pd.DataFrame(summaries)


def analyze(run, output):
    contract, terminal = read(run / "contract.json"), read(run / "complete.json")
    mode = contract["mode"]
    if (contract["seeds"] != terminal["seeds"] or contract["test_truth_access_count"] or terminal["test_truth_access_count"]
            or terminal["per_round_sha256"] != sha256_file(run / "per_round.csv")):
        raise RuntimeError("Task C result has no valid terminal capability and metric seal")
    public = pd.read_csv(SOURCE_DATA, usecols=lambda name: name in FEATURE_COLUMNS, dtype={"sample_id": str})
    ratio = public["PE/EA"].str.split("/", expand=True).to_numpy(float)
    public["EA_fraction"] = ratio[:, 1] / ratio.sum(axis=1)
    points, response, threshold_rows = [], [], []
    for seed in contract["seeds"]:
        split = formal_partition(seed)
        indices = split.loc[split.role.eq("validation"), "canonical_index"].to_numpy()
        truth = RestrictedLabelStore(SOURCE_DATA, split).reveal(public.sample_id.iloc[indices].tolist(), "initial_fit")
        complete = read(run / f"seed_{seed}" / "complete.json")
        signatures = {(row["method"], row["budget"]): row["fit_sha256"] for row in complete["per_round_metrics"]}
        for method in METHODS:
            route = run / "rounds" / f"seed_{seed}" / method
            source = read(route / "source.json")
            curve = []
            for budget in range(WINDOWS[mode][0], WINDOWS[mode][1] + 1, 32):
                directory = route / f"round_{budget_round(budget):02d}"
                path = directory / "fit_receipt.json"
                fit = read(path)
                if sha256_file(path) != signatures[(method, budget)] or fit["test_truth_access_count"]:
                    raise RuntimeError(f"Unsealed round or test truth access at {directory}")
                if not np.array_equal(checked_array(directory, fit, "validation_indices"), indices):
                    raise RuntimeError(f"Different validation rows at {directory}")
                pred = checked_array(directory, fit, "validation_predictions")
                metrics = point_metrics(truth, pred, source["target_scales"])
                if not all(np.isclose(metrics[key], fit["validation"][key], rtol=0, atol=2e-7) for key in metrics):
                    raise RuntimeError(f"Validation metrics do not reproduce at {directory}")
                selection = directory / "selection_receipt.json"
                selected = read(selection) if selection.exists() else {}
                fit_seconds = fit["training_timing"].get("training_validation_checkpoint_seconds", 0)
                grad = selected.get("acquisition_contract", {}).get("audit", {})
                points.append({"seed": seed, "budget": budget, "method": method, **metrics,
                               "training_seconds": fit_seconds, "selection_seconds": selected.get("elapsed_seconds", 0),
                               "gradient_bank_seconds": grad.get("gradient_bank_seconds", 0),
                               "gradient_bank_reused": grad.get("gradient_cache_reused", False),
                               "prefix_fit_reused": fit.get("reused_identical_ordered_prefix", False),
                               "fit_receipt_sha256": signatures[(method, budget)]})
                curve.append((budget, metrics[METRIC]))
                for audit in validation_response(public, indices, truth, pred[:, (1, 4)]):
                    response.append({"seed": seed, "method": method, "budget": budget, **audit})
            for threshold in THRESHOLDS:
                hit = next((budget for budget, score in curve if score <= threshold), None)
                threshold_rows.append({"seed": seed, "method": method, "threshold": threshold,
                                       "observed_budget": hit if hit is not None else curve[-1][0],
                                       "already_met_at_anchor": hit == curve[0][0], "right_censored": hit is None})
    table = pd.DataFrame(points)
    segments = FULL_SEGMENTS if mode == "full" else (WINDOWS["late"],)
    paired, summary = aggregate(table, segments)
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("paired_rounds", table), ("paired_aulc", paired), ("summary", summary),
                       ("strict_condition_response", pd.DataFrame(response)), ("thresholds", pd.DataFrame(threshold_rows))):
        data.to_csv(output / f"{name}.csv", index=False)
    (output / "receipt.json").write_text(json.dumps({
        "mode": mode, "run_terminal_sha256": sha256_file(run / "complete.json"), "verified_rounds": len(table),
        "strict_response_rows": len(response), "threshold_rows": len(threshold_rows),
        "sealed_test_label_read_count": 0, "new_fits": 0, "new_acquisition_label_read_count": 0,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.run, args.output)
