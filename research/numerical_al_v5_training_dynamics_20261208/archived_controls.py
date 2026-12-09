"""Build the five-seed V3 L333–653 archival control comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V3 = ROOT / "studies/active_learning/numerical_al_v3_long_horizon_20261129/reports/sealed_L1485/per_round.csv"
N0 = ROOT / "research/scientific_active_learning_agent_20261207/results/n0_h2_l653_42030/per_round.csv"
METRIC = "combined_normalized_rmse"
METHODS = {
    "gradient_ivr32": ("Current-U IVR", "#166088"),
    "hybrid": ("Hybrid K3", "#3a7d44"),
    "core_set32": ("Core-set", "#785589"),
    "cw_lcmd": ("CW-LCMD", "#b97224"),
    "fixed_chemical32": ("Fixed chemical", "#b2505c"),
    "random": ("Random", "#575b63"),
}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def histories(config):
    first, last = config["formal_window"]
    budgets = np.arange(first, last + 1, config["batch_size"])
    seeds = config["pre_result_seeds"]
    frame = pd.read_csv(V3).loc[lambda d: d.active_labels.isin(budgets)].copy()
    columns = ["method", "seed", "active_labels"]
    full = pd.MultiIndex.from_product([list(METHODS), seeds, budgets], names=columns)
    if frame.duplicated(columns).any() or set(frame.set_index(columns).index) != set(full):
        raise ValueError("Incomplete V3 archive window")
    start = frame[frame.active_labels == budgets[0]].groupby("seed").checkpoint_sha256.nunique()
    if not start.eq(1).all():
        raise ValueError("V3 initial model weights disagree")
    baseline = frame[frame.method == "gradient_ivr32"]
    n0 = pd.read_csv(N0).query("method == 'N0'").rename(columns={"budget": "active_labels"})
    duplicate_keys = ["seed", "active_labels"]
    match_columns = [METRIC, "V1_rmse", "V2_rmse", "checkpoint_sha256"]
    if len(n0) != 2 * len(baseline) or not n0.groupby(duplicate_keys).size().eq(2).all():
        raise ValueError("Expected two prior N0 source lineages at every node")
    for provenance, n0_subset in n0.groupby("provenance"):
        cross = baseline.merge(n0_subset, on=duplicate_keys, suffixes=("_v3", "_n0"), validate="1:1")
        if len(cross) != len(baseline) or not all(
            (cross[col + "_v3"] == cross[col + "_n0"]).all() for col in match_columns
        ):
            raise ValueError(f"N0/V3 mismatch for {provenance}")
    frame["study"] = "V3 archived"
    frame["budget_window"] = f"L{budgets[0]}–{budgets[-1]}"
    frame["matches_scientific_n0"] = frame.method == "gradient_ivr32"
    return frame, budgets


def paired(frame, window):
    groups = frame.sort_values("active_labels").groupby(["method", "seed"])
    rows = []
    for (method, seed), group in groups:
        endpoint = group.iloc[-1]
        rows.append({
            "method": method,
            "seed": seed,
            "aulc": np.trapezoid(group[METRIC], group.active_labels) / (window[-1] - window[0]),
            "endpoint_nrmse": endpoint[METRIC],
            "endpoint_v1_rmse": endpoint.V1_rmse,
            "endpoint_v2_rmse": endpoint.V2_rmse,
            "endpoint_v1_r2": endpoint.V1_r2,
            "endpoint_v2_r2": endpoint.V2_r2,
        })
    metric = pd.DataFrame(rows)
    compare = metric[metric.method == "gradient_ivr32"].set_index("seed")
    for col in ("aulc", "endpoint_nrmse", "endpoint_v1_rmse", "endpoint_v2_rmse", "endpoint_v1_r2", "endpoint_v2_r2"):
        metric[f"delta_{col}_vs_ivr"] = metric[col] - metric.seed.map(compare[col])
    return metric


def curves(frame, destination, window):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True, layout="constrained")
    for panel, (method, (name, color)) in zip(axes.ravel(), METHODS.items(), strict=True):
        group = frame[frame.method == method]
        for _, route in group.groupby("seed"):
            panel.plot(route.active_labels, route[METRIC], color=color, alpha=0.33, linewidth=1)
        mean = group.groupby("active_labels")[METRIC].mean()
        panel.plot(mean.index, mean, color=color, linewidth=2.7)
        panel.set_title(name, loc="left")
        panel.set_xticks([window[0], window[len(window) // 2], window[-1]])
        panel.grid(alpha=0.15)
    fig.suptitle("Archived Numerical V3 · five-seed learning curves")
    fig.supxlabel("Active training labels")
    fig.supylabel("Combined development NRMSE")
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def plot_paired(metric, destination):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4), sharey=True, layout="constrained")
    controls = [item for item in METHODS if item != "gradient_ivr32"]
    for ax, column, label in zip(axes, ["aulc", "endpoint_nrmse"], ["AULC", "L653 NRMSE"], strict=True):
        field = f"delta_{column}_vs_ivr"
        ax.axvline(0, color="#555555", linewidth=0.8)
        for y, method in enumerate(controls):
            group = metric[metric.method == method].sort_values("seed")
            _, color = METHODS[method]
            ax.scatter(group[field], y + np.linspace(-0.15, 0.15, len(group)), color=color,
                       s=30, alpha=0.6)
            ax.scatter(group[field].mean(), y, edgecolor="#1a1a1a", facecolor=color, marker="D", s=48)
        ax.set_yticks(range(len(controls)), [METHODS[method][0] for method in controls])
        ax.set_xlabel(f"{label} difference vs Current-U IVR")
        ax.grid(axis="x", alpha=0.18)
    axes[0].invert_yaxis()
    fig.suptitle("Archived Numerical V3 · five seed pairs per method")
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((HERE / "FROZEN_CONFIG.json").read_text())
    frame, window = histories(config)
    pair = paired(frame, window)
    names = ("per_round.csv", "per_seed_paired.csv", "learning_curves.png", "aulc_endpoint_paired.png")
    frame.to_csv(args.output / names[0], index=False)
    pair.to_csv(args.output / names[1], index=False)
    curves(frame, args.output / names[2], window)
    plot_paired(pair, args.output / names[3])
    provenance = {
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (V3, N0)},
        "derived_file_sha256": {name: sha256(args.output / name) for name in names},
        "new_full_fits": 0, "v3_nodes": len(frame), "paired_tuples": len(pair),
        "n0_checkpoint_and_metric_matches": 55, "v3_common_l333_checkpoint_matches": 5,
    }
    (args.output / "run_receipt.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
