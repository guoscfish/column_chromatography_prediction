"""Plot matched-menu hindsight headroom and near-equal-IVR real gaps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.qgeognn_al.artifacts import sha256_file

PANELS = {
    ("Task C", 333): "Single replacement, L333",
    ("Task D", 333): "Three-arm, L333",
    ("LLM-first", 333): "Six-arm, L333",
    ("V4 common", 333): "V4 common, L333",
    ("Historical Stagewise", 525): "Historical handoff, L525",
    ("V4 IVR origin", 813): "V4 IVR origin, L813",
    ("Prior V5 dynamics", 333): "V5 dynamics, L333",
    ("Prior V5 dynamics", 525): "V5 dynamics, L525",
}


def render(directory, output):
    menus = pd.read_csv(directory / "within_menu.csv")
    pairs = pd.read_csv(directory / "within_menu_pairs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), layout="constrained")
    for i, ((study, budget), label) in enumerate(PANELS.items()):
        vals = menus.loc[menus.study.eq(study) & menus.budget.eq(budget), "a0_menu_headroom_nrmse"]
        axes[0].scatter(vals, np.full(len(vals), i), s=22, color="#3c7682", alpha=.7,
                        label="Seed" if i == 0 else None)
        axes[0].plot([vals.mean()], [i], "D", color="#9b4a34", markersize=5, label="Mean" if i == 0 else None)
    axes[0].set_yticks(np.arange(len(PANELS)), list(PANELS.values()))
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Real NRMSE gap to best batch in each menu")
    axes[0].set_title("Development headroom off the IVR arm")
    axes[0].grid(axis="x", alpha=.23)
    axes[0].legend(loc="lower right", frameon=False)
    colors = {"concordant": "#3b7784", "discordant": "#ac4e3c", "tie": "#777777"}
    for tag, rows in pairs.groupby("direction"):
        axes[1].scatter(rows.relative_proxy_gap.clip(lower=1e-9), rows.absolute_nrmse_gap,
                        color=colors[tag], label=tag, alpha=.7, s=16)
    axes[1].set_xscale("log")
    axes[1].axvline(.01, color="#666666", linestyle="--", alpha=.6)
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].set_xlabel("IVR proxy gap / larger absolute IVR gain")
    axes[1].set_ylabel("Absolute real NRMSE gap")
    axes[1].set_title("Two distinct batches from the same state")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    output.with_suffix(".receipt.json").write_text(json.dumps({
        "figure_sha256": sha256_file(output), "plot_script_sha256": sha256_file(Path(__file__)),
        "inputs": {name: sha256_file(directory / name) for name in ("within_menu.csv", "within_menu_pairs.csv")},
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.directory, args.output)
