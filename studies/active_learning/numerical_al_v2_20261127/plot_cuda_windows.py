"""Plot sealed validation points and paired AULC without smoothing."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .states import CONFIG

STYLES = {
    "random": ("Random", "#818995"), "hybrid": ("Hybrid", "#2158A8"),
    "cw_lcmd": ("CW-LCMD", "#A16500"), "center_width_lcmd": ("CW-LCMD", "#A16500"),
    "qbc32": ("QBC", "#D33F66"), "core_set32": ("Core-set", "#008971"),
    "gradient_ivr32": ("Gradient-IVR", "#9534A4"), "ensemble_ivr32": ("Ensemble-IVR", "#007FAD"),
    "emcm_mse32": ("EMCM-MSE", "#663D30"),
}


def curves(raw, paired, stage, path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")
    first, second = axes
    for method, arm in raw.groupby("method", sort=False):
        name, color = STYLES[method]
        for _, single in arm.groupby("seed"):
            single = single.sort_values("budget")
            first.plot(single.budget, single.combined_normalized_rmse, color=color, alpha=0.14,
                       linewidth=1, zorder=1)
        summary = arm.groupby("budget").combined_normalized_rmse.agg(["mean", "count"])
        seed_count = int(summary["count"].min())
        full_count = len(CONFIG["stage_a"]["seeds"])
        first.plot(summary.index, summary["mean"], color=color, marker="o", linewidth=2,
                   linestyle="-" if seed_count == full_count else "--",
                   label=f"{name} ({seed_count}/{full_count})", zorder=2)
    first.set(xlabel="Labeled experimental rows", ylabel="Validation combined NRMSE",
              xticks=CONFIG[f"stage_{stage.lower()}"]["budgets"])
    first.grid(axis="y", alpha=0.22)
    first.legend(frameon=False, ncol=2, fontsize=9)

    compared = paired[paired.method.ne("hybrid")]
    y_positions = []
    labels = []
    for y, (method, arm) in enumerate(compared.groupby("method", sort=False)):
        name, color = STYLES[method]
        values = arm.delta_nrmse_aulc.to_numpy()
        offset = np.linspace(-0.16, 0.16, len(values))
        second.scatter(values, y + offset, color=color, s=27, alpha=0.7)
        second.scatter(values.mean(), y, color=color, marker="D", s=50, edgecolor="white", linewidth=0.8)
        y_positions.append(y)
        labels.append(name)
    second.axvline(0.0, color="#444444", linewidth=1)
    second.set(xlabel="Paired validation AULC minus Hybrid", yticks=y_positions, yticklabels=labels)
    second.invert_yaxis()
    second.grid(axis="x", alpha=0.22)
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("A", "B"), required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    raw = pd.read_csv(args.summary / "validation_points.csv")
    paired = pd.read_csv(args.summary / "paired_to_hybrid.csv")
    curves(raw, paired, args.stage, args.summary / "validation_and_paired_aulc.png")


if __name__ == "__main__":
    main()
