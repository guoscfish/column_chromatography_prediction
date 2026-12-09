"""Plot pairwise differences between the sealed exact-gradient checkpoint banks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    result = json.loads(args.receipt.read_text())
    stages = [stage.replace("epoch_", "Epoch ").replace("best", "Best") for stage in result["stage_order"]]
    panels = (
        ("CKA", "Centered kernel alignment", 1, ".2f"),
        ("singleton_spearman", "Singleton ranking (Spearman)", 1, ".2f"),
        ("independent_greedy_B32_overlap", "Shared B32 rows", 32, ".0f"),
    )

    figure, axes = plt.subplots(1, len(panels), figsize=(10.8, 3.7), layout="constrained")
    for axis, (field, title, scale, digits) in zip(axes, panels, strict=True):
        values = np.asarray(result[field])
        axis.imshow(values, cmap="cividis", vmin=0, vmax=scale, interpolation="nearest")
        axis.set(xticks=range(len(stages)), xticklabels=stages, yticks=range(len(stages)), yticklabels=stages,
                 title=title)
        axis.tick_params(length=0, labelsize=9)
        for (row, column), value in np.ndenumerate(values):
            axis.text(column, row, format(value, digits), va="center", ha="center", fontsize=10,
                      color="#ffffff" if value < scale * 0.6 else "#111111")
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.suptitle("Training-stage drift in exact GPU gradients", fontsize=15, fontweight="bold")
    figure.supxlabel(f"Seed 157 · L333 · {result['full_pool_rows']:,} legal L+U rows · 128D joint q50 CountSketch",
                     fontsize=10)
    figure.savefig(args.output, dpi=170, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
