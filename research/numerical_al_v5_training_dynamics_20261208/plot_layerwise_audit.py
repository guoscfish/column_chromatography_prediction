"""Render the label-free layerwise comparison receipt as a standalone diagnostic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def render(receipt: Path, output: Path):
    audit = json.loads(receipt.read_text())
    states = audit["states"]
    names = ["Full network", "Prediction head", "Graph backbone", "Condition branch"]
    colors = ["#426978", "#c7533a"]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.8), layout="constrained")
    for axis, key, label in (
        (axes[0, 0], "overlap_B32_to_all", "Rows shared with full-network B32"),
        (axes[0, 1], "standalone_cpu_median_seconds", "Extraction time for 16 rows (s)"),
        (axes[1, 0], "effective_rank", "Effective rank of joint q50 kernel"),
    ):
        for offset, state, color in zip((-.19, .19), states, colors, strict=True):
            values = [method[key] for method in state["methods"]]
            axis.bar(x + offset, values, width=.34, label=f"L{state['source_budget']}", color=color)
        axis.set_xticks(x, names, rotation=14, ha="right")
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=.24)
    axes[0, 0].set_ylim(0, 35)
    axes[0, 0].legend(frameon=False, ncol=2)
    axes[1, 1].bar(x, list(audit["same_rows_L333_to_L525_CKA"].values()), width=.52, color="#557b52")
    axes[1, 1].set_xticks(x, names, rotation=14, ha="right")
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].set_ylabel("Centered kernel alignment on common rows")
    axes[1, 1].grid(axis="y", alpha=.24)
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    support = "full frozen pools" if audit["full_pool"] else "fixed 16 labeled + 64 candidate rows"
    fig.suptitle(f"Seed 157 layerwise IVR mechanism comparison • {support}", fontsize=13)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.receipt, args.output)
