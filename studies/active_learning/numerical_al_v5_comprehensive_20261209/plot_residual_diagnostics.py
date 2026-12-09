"""Draw paired held-out NLL changes for the four cross-fit budgets and schemes."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--by-seed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.by_seed).pivot(index=["seed", "budget", "scheme"], columns="variant", values="joint_nll")
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
    colors = {"R1": "#b07334", "R2": "#488999", "R3": "#44347a"}
    for ax, budget in zip(axes, (333, 813), strict=True):
        for x, scheme in enumerate(("compound", "row")):
            cell = data.xs((budget, scheme), level=("budget", "scheme"))
            for offset, method in zip((-.22, 0, .22), colors, strict=True):
                changes = (cell[method] - cell.R0).to_numpy()
                ax.scatter(x + offset + np.linspace(-.034, .034, len(changes)), changes,
                           color=colors[method], s=24, alpha=.75, label=method if x == 0 else None)
                ax.hlines(changes.mean(), x + offset - .085, x + offset + .085, colors=colors[method], linewidth=2.4)
        ax.axhline(0, color="#777777", linewidth=.8)
        ax.set(xticks=[0, 1], xticklabels=["Compound holdout", "Row holdout"], title=f"L{budget}")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Change in joint NLL vs R0")
    axes[1].legend(frameon=False, loc="upper right")
    figure.suptitle("Held-out cross-fit residual models")
    figure.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
