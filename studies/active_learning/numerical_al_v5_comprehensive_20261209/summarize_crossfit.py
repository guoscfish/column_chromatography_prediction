"""Aggregate complete cross-fit cells and retain the row/compound estimand."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.qgeognn_al.artifacts import sha256_file


def read_case(path):
    record = json.loads(path.read_text())
    if record["test_truth_access_count"] or record["official_validation_fit_or_tuning_rows"]:
        raise RuntimeError(f"Cross-fit label boundary changed: {path}")
    seed = int(path.parent.parent.parent.name.removeprefix("seed_"))
    covariance = np.asarray(record["covariance"]["sample_covariance"])
    fields = record["heldout_residual_only_probability"]
    timing = sum(fold["elapsed_seconds"] for fold in record["folds"])
    grouped = {}
    for item in fields:
        grouped.setdefault(item["variant"], []).append(item)
    result = []
    for variant, rows in grouped.items():
        counts = [row["heldout_rows"] for row in rows]
        if sum(counts) != record["rows"] or len(rows) != record["outer_folds"]:
            raise RuntimeError(f"Incomplete held-out fold score denominator: {path}")
        average = lambda key: np.average([row[key] for row in rows], weights=counts, axis=0)
        coverage = average("endpoint_coverage")
        width = average("endpoint_mean_interval_width")
        result.append({
            "seed": seed, "budget": record["rows"], "scheme": record["scheme"], "variant": variant,
            "variance_v1": covariance[0, 0], "variance_v2": covariance[1, 1],
            "covariance_v1_v2": covariance[0, 1],
            "correlation": covariance[0, 1] / np.sqrt(np.prod(covariance.diagonal())),
            "shrinkage": record["covariance"]["shrinkage_alpha"],
            "condition_number": record["covariance"]["condition_numbers"][variant],
            "joint_nll": average("joint_mean_nll"), "coverage_v1": coverage[0], "coverage_v2": coverage[1],
            "width_v1": width[0], "width_v2": width[1], "crossfit_fits": len(rows),
            "shared_crossfit_seconds": timing, "receipt_sha256": sha256_file(path),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crossfit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    points = pd.DataFrame([row for path in sorted(args.crossfit.glob("seed_*/L*/*/crossfit_receipt.json"))
                           for row in read_case(path)])
    if points.empty or points.duplicated(["seed", "budget", "scheme", "variant"]).any():
        raise RuntimeError("Expected uniquely keyed sealed cross-fit states")
    averages = points.groupby(["budget", "scheme", "variant"], as_index=False).agg(
        seeds=("seed", "nunique"), mean_joint_nll=("joint_nll", "mean"),
        mean_coverage_v1=("coverage_v1", "mean"), mean_coverage_v2=("coverage_v2", "mean"),
        mean_width_v1=("width_v1", "mean"), mean_width_v2=("width_v2", "mean"),
        median_residual_correlation=("correlation", "median"), mean_shrinkage=("shrinkage", "mean"),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    points.to_csv(args.output / "residual_crossfit_by_seed.csv", index=False)
    averages.to_csv(args.output / "residual_crossfit_summary.csv", index=False)


if __name__ == "__main__":
    main()
