"""Plot a sealed L429 development comparison, keeping the two origins separate."""

import argparse
import csv
from itertools import product
from math import isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .preflight import BUDGETS, SEEDS, STUDY


ARMS = {
    "S": ("Scientific continuation · archived A1", "#0072b2", "-", "o"),
    "N": ("Current-U IVR switch · new fit", "#b64802", "--", "s"),
}
NUMERIC_ORIGIN_ARMS = {
    "S": ("Scientific switch · Sol/max", "#0072b2", "-", "o"),
    "N": ("Current-U IVR continuation · archived V4", "#b64802", "--", "s"),
}
ORIGINS = {"s": ("Scientific", ARMS), "n": ("Numerical", NUMERIC_ORIGIN_ARMS)}
WINDOW_COLORS = ("#66849a", "#26394b")


def read_table(path, key_fields, value_fields):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {}
        for row in csv.DictReader(handle):
            key = tuple(row[field] if field == "strategy" else int(row[field]) for field in key_fields)
            values = tuple(float(row[field]) for field in value_fields)
            if key in rows or any(not isfinite(value) for value in values):
                raise ValueError(f"Duplicate or non-finite result in {path}: {key}")
            rows[key] = values
    return rows


def read_sealed_comparison(evidence, origin):
    nodes = read_table(evidence / f"{origin}_origin_learning_nodes.csv",
                       ("seed", "strategy", "budget"), ("combined_normalized_rmse",))
    pairs = read_table(evidence / f"{origin}_origin_paired.csv", ("seed", "end_budget"),
                       ("s_aulc", "n_aulc", "delta_n_minus_s"))
    present = {seed for seed, _ in pairs}
    seeds = tuple(seed for seed in SEEDS if seed in present)
    if not seeds or set(nodes) != set(product(seeds, ARMS, BUDGETS)) or set(pairs) != set(product(seeds, BUDGETS[1:])):
        raise ValueError("Expected complete S/N nodes and both paired windows for each sealed seed")
    for s, n, delta in pairs.values():
        if abs((n - s) - delta) > 1e-10:
            raise ValueError("AULC table does not satisfy the N minus S convention")
    return seeds, nodes, pairs


def learning_curves(evidence, origin, seeds, nodes):
    origin_name, arms = ORIGINS[origin]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.1), sharex=True, sharey=True, layout="constrained")
    panels = list(axes.flat)
    for seed, axis in zip(seeds, panels):
        for strategy, (_, color, linestyle, marker) in arms.items():
            values = [nodes[seed, strategy, budget][0] for budget in BUDGETS]
            axis.plot(BUDGETS, values, color=color, linestyle=linestyle, marker=marker,
                      markersize=4.5, linewidth=1.8)
        axis.set_title(f"Seed {seed}", loc="left", fontsize=10)
        axis.set_xticks(BUDGETS)
        axis.tick_params(labelbottom=True, labelsize=9)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in panels[len(seeds):]:
        axis.set_axis_off()
    legend = [Line2D([], [], color=color, label=label, linestyle=linestyle, marker=marker)
              for label, color, linestyle, marker in arms.values()]
    panels[-1].legend(handles=legend, loc="center", frameon=False, fontsize=9)
    fig.suptitle(f"{origin_name}-origin L429 · development learning curves ({len(seeds)}/{len(SEEDS)} seeds)")
    fig.supxlabel("Label budget")
    fig.supylabel("Development combined NRMSE")
    fig.savefig(evidence / f"{origin}_origin_learning_curves.png", dpi=180)
    plt.close(fig)


def paired_aulc(evidence, origin, seeds, pairs):
    height = 0.29
    fig, axis = plt.subplots(figsize=(8, 4.15), layout="constrained")
    values = []
    for budget, color, shift in zip(BUDGETS[1:], WINDOW_COLORS, (-height / 2, height / 2)):
        deltas = [pairs[seed, budget][2] for seed in seeds]
        values.extend(deltas)
        bars = axis.barh([i + shift for i in range(len(seeds))], deltas, height=height, color=color,
                         label=f"L{BUDGETS[0]}–L{budget}")
        axis.bar_label(bars, labels=[f"{value:+.4f}" for value in deltas], padding=3, fontsize=8)
    limit = max(abs(value) for value in values) or 0.01
    axis.set_xlim(-1.28 * limit, 1.28 * limit)
    axis.axvline(0, color="#27333e", linewidth=0.8)
    axis.set_yticks(range(len(seeds)), labels=[str(seed) for seed in seeds])
    axis.invert_yaxis()
    axis.set_ylabel("Seed")
    axis.set_xlabel("Development AULC difference, N minus S (negative favors IVR)")
    axis.grid(axis="x", alpha=0.22)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncols=2)
    origin_name, _ = ORIGINS[origin]
    fig.suptitle(f"{origin_name}-origin L429 · paired local AULC ({len(seeds)}/{len(SEEDS)} seeds)")
    fig.savefig(evidence / f"{origin}_origin_paired_aulc.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=STUDY / "evidence")
    parser.add_argument("--origin", choices=ORIGINS, default="s")
    args = parser.parse_args()
    files = (f"{args.origin}_origin_{stem}.csv" for stem in ("learning_nodes", "paired"))
    missing = [name for name in files if not (args.evidence / name).is_file()]
    if missing:
        parser.error(f"No sealed comparison available: missing {', '.join(missing)} in {args.evidence}")
    seeds, nodes, pairs = read_sealed_comparison(args.evidence, args.origin)
    learning_curves(args.evidence, args.origin, seeds, nodes)
    paired_aulc(args.evidence, args.origin, seeds, pairs)


if __name__ == "__main__":
    main()
