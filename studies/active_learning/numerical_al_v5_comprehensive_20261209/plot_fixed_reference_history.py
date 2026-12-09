"""Plot historical paired training effects and same-state risk reranking."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(data, output):
    paired = pd.read_csv(data / "v4_paired_seed_summary.csv")
    late = pd.read_csv(data / "v4_archived_l1229_replay.csv")
    seeds = sorted(paired.seed.unique())
    positions = np.arange(len(seeds))
    figure, panels = plt.subplots(1, 2, figsize=(10.6, 4), layout="constrained")
    a, b = panels

    for phase, shift, label, color in (("A", -0.12, "L333–525", "#3b73a6"), ("B", 0.12, "L813–909", "#ae6242")):
        values = paired.loc[paired.phase.eq(phase)].sort_values("seed").paired_aulc_delta
        a.scatter(positions + shift, values, label=label, color=color, edgecolor="white", linewidth=0.5, s=60)
    a.axhline(0, color="#566167", linewidth=0.8)
    a.set(title="Five-seed cold-start effects", ylabel="AULC difference (Fixed-U0 − Current-U)",
          xlabel="Outer seed", xticks=positions, xticklabels=seeds)
    a.legend(frameon=False)

    b.scatter(late.intersection, late.fixed_target_final_risk_improvement_pct, color="#3b73a6",
              label="Fixed-U0 reference", s=57, edgecolor="white", linewidth=0.5)
    b.scatter(late.intersection, late.current_target_final_risk_improvement_pct, color="#ae6242",
              label="Current-U reference", s=57, edgecolor="white", linewidth=0.5)
    b.axhline(0, color="#566167", linewidth=0.8)
    b.set(title="L1229 same-state proxy effects", xlabel="Rows shared by the two B32 batches",
          ylabel="Final risk reduction vs Current-U batch (%)", xticks=range(10, 23, 2))
    b.legend(frameon=False)

    for axis in panels:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e4e8ea", linewidth=0.65)
        axis.set_axisbelow(True)
    figure.suptitle("Changing the reference population in Gradient-IVR", fontsize=14, fontweight="bold")
    figure.savefig(output, dpi=170, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.data, args.output)
