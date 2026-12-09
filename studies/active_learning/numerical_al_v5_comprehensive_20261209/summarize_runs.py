"""Report unaltered, receipt-bound learning curves and paired fixed-budget effects."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from src.qgeognn_al.artifacts import sha256_file

SCORE = "combined_normalized_rmse"
WINDOWS = ((333, 525), (525, 813), (813, 909), (813, 1005), (333, 1005), (813, 1485), (333, 1485), (1229, 1325))


def read_round(path):
    notice = json.loads(path.read_text())
    fit = notice["fit"]
    validation_path = path.parent / "validation_predictions.npy"
    checkpoint = path.parent / "model/best.pt"
    if (notice["test_truth_access_count"] != 0
            or sha256_file(checkpoint) != fit["checkpoint_sha256"]
            or sha256_file(validation_path) != notice["files"][validation_path.name]):
        raise RuntimeError(f"Invalid fit or validation prediction seal {path}")
    record = {key: notice[key] for key in ("seed", "method", "round", "active_labels")}
    record.update(notice["validation"])
    record["fit_wall_seconds"] = notice.get("fit_wall_seconds", 0)
    record["main_fit_count"] = int(not notice["reused_stage_a"])
    record["main_train_seconds"] = notice.get("training_timing", {}).get("training_validation_checkpoint_seconds", 0)
    record["diagnostic_seconds"] = notice.get("diagnostic_wall_seconds", 0)
    record["fit_receipt_sha256"] = sha256_file(path)
    selection_path = path.parent / "selection_receipt.json"
    if selection_path.is_file():
        choice = json.loads(selection_path.read_text())
        if choice["test_truth_access_count"] or choice["fit_receipt_sha256"] != record["fit_receipt_sha256"]:
            raise RuntimeError(f"Selection detached from frozen fit {path}")
        audit = choice["acquisition_contract"].get("audit", {})
        record["selection_including_gradient_seconds"] = choice["elapsed_seconds"]
        record["gradient_seconds"] = audit.get("gradient_bank_seconds", 0)
        record["selected_batch_labels"] = len(choice["outgoing_ids"])
        record["auxiliary_train_seconds"] = sum(member.get("training_seconds", 0)
                                               for member in choice["auxiliary_fits"] if not member.get("reused"))
        record["auxiliary_fit_count"] = sum(not member.get("reused") for member in choice["auxiliary_fits"])
    return record


def summarize(points, thresholds):
    phases, crossings = [], []
    for (seed, method), group in points.groupby(["seed", "method"], sort=True):
        ordered = group.sort_values("active_labels")
        budgets = ordered.active_labels.to_numpy()
        values = ordered[SCORE].to_numpy()
        if len(budgets) > 1 and not np.all(np.diff(budgets) == 32):
            raise RuntimeError(f"Noncontiguous budget sequence for {method} seed {seed}")
        for start, end in WINDOWS:
            mask = (budgets >= start) & (budgets <= end)
            if np.array_equal(budgets[mask], np.arange(start, end + 1, 32)):
                area = float(np.trapezoid(values[mask], budgets[mask]))
                phases.append({"seed": seed, "method": method, "start": start, "end": end,
                               "raw_aulc": area, "mean_nrmse": area / (end - start)})
        for threshold in thresholds:
            crossings_at_budget = budgets[values <= threshold]
            reached = int(crossings_at_budget[0]) if len(crossings_at_budget) else None
            crossings.append({"seed": seed, "method": method, "threshold": threshold,
                              "observed_start": budgets[0], "observed_end": budgets[-1],
                              "labels_to_target": reached, "right_censored": reached is None,
                              "first_observed_is_below_target": values[0] <= threshold,
                              "restricted_labels_to_target": budgets[-1] if reached is None else reached})
    return pd.DataFrame(phases), pd.DataFrame(crossings)


def paired(areas, baseline):
    if areas.empty or not baseline:
        return pd.DataFrame(), pd.DataFrame()
    keys = ["seed", "start", "end"]
    control = areas.loc[areas.method.eq(baseline), [*keys, "mean_nrmse"]]
    left = areas.loc[areas.method.ne(baseline)]
    pairs = left.merge(control, on=keys, suffixes=("", "_baseline"), validate="many_to_one")
    pairs["baseline"] = baseline
    pairs["delta_mean_nrmse"] = pairs.mean_nrmse - pairs.mean_nrmse_baseline
    rows = []
    for (method, start, end), group in pairs.groupby(["method", "start", "end"], sort=True):
        d = group.delta_mean_nrmse
        n = len(group)
        uncertainty = float(t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
        rows.append({"method": method, "baseline": baseline, "start": start, "end": end, "paired_seeds": n,
                     "wins": int((d < 0).sum()), "mean_delta_nrmse": d.mean(),
                     "mean_relative_delta": d.mean() / group.mean_nrmse_baseline.mean(),
                     "sd_delta": d.std(ddof=1), "paired_t_ci95_low": d.mean() - uncertainty,
                     "paired_t_ci95_high": d.mean() + uncertainty})
    return pairs, pd.DataFrame(rows)


def label_savings(crossings, baseline):
    if crossings.empty or not baseline:
        return pd.DataFrame()
    keys = ["seed", "threshold", "observed_start", "observed_end"]
    comparisons = ["labels_to_target", "right_censored", "restricted_labels_to_target"]
    control = crossings.loc[crossings.method.eq(baseline), [*keys, *comparisons]]
    candidate = crossings.loc[crossings.method.ne(baseline)]
    matched = candidate.merge(control, on=keys, suffixes=("", "_baseline"), validate="many_to_one")
    matched["baseline"] = baseline
    matched["restricted_labels_saved"] = (
        matched.restricted_labels_to_target_baseline - matched.restricted_labels_to_target
    )
    both = ~matched.right_censored & ~matched.right_censored_baseline
    matched["all_observed_labels_saved"] = (
        matched.labels_to_target_baseline - matched.labels_to_target
    ).where(both)
    additional = matched.labels_to_target_baseline - matched.observed_start
    matched["incremental_saving_fraction_when_both_reached"] = (
        matched.all_observed_labels_saved / additional.where(additional.gt(0))
    )
    return matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline")
    parser.add_argument("--thresholds", type=float, nargs="+", required=True)
    args = parser.parse_args()
    points = pd.DataFrame([read_round(path) for root in args.rounds
                           for path in sorted(root.glob("*/round_*/fit_receipt.json"))])
    if points.empty:
        raise RuntimeError("No sealed round receipts available")
    areas, crossings = summarize(points, args.thresholds)
    pairs, effects = paired(areas, args.baseline)
    savings = label_savings(crossings, args.baseline)
    args.output.mkdir(parents=True, exist_ok=True)
    for file, table in (("rounds", points), ("aulc", areas), ("thresholds", crossings),
                        ("paired_aulc", pairs), ("paired_effects", effects), ("paired_label_savings", savings)):
        table.to_csv(args.output / f"{file}.csv", index=False)


if __name__ == "__main__":
    main()
