"""Draw historical learning curves and local paired AULC from Phase 0A CSV exports."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D


EVIDENCE = Path(__file__).resolve().parent / "evidence"
SEEDS = (157, 887, 2357, 6101, 12203)
COLORS = ("#0072b2", "#d55e00", "#009e73", "#8a5690", "#6a5436")
COHORTS = (
    ("Task_D_L333", "Task D · shared L333", "B", "A"),
    ("Scientific_L525", "Scientific PureLLM origin · L525", "pure", "switch"),
)
WINDOWS = (
    ("Task_D_L333", 365, "Task D 333–365"),
    ("Task_D_L333", 397, "Task D 333–397"),
    ("Task_D_L333", 429, "Task D 333–429"),
    ("Scientific_L525", 557, "Scientific origin 525–557"),
    ("Scientific_L525", 589, "Scientific origin 525–589"),
    ("Scientific_L525", 653, "Scientific origin 525–653"),
    ("V4_L333", 365, "V4 historical replay 333–365"),
    ("Historical_L525", 653, "Historical replay 525–653"),
    ("Historical_L525", 813, "Historical replay 525–813"),
)


def read_table(filename):
    with (EVIDENCE / filename).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def learning_curves():
    rows = read_table("learning_curve_nodes.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")
    for axis, (cohort, title, scientific, numeric) in zip(axes, COHORTS):
        for seed, color in zip(SEEDS, COLORS):
            for arm, style in ((scientific, "-"), (numeric, "--")):
                points = sorted(
                    (int(r["budget"]), float(r["combined_normalized_rmse"])) for r in rows
                    if r["cohort"] == cohort and int(r["seed"]) == seed and r["arm"] == arm
                )
                x, y = zip(*points)
                axis.plot(x, y, marker="o", markersize=3, linestyle=style, color=color)
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xlabel("Label budget")
        axis.set_xticks(x)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Development combined NRMSE")
    handles = [Line2D([0], [0], color=color, label=str(seed)) for seed, color in zip(SEEDS, COLORS)]
    handles += [Line2D([0], [0], color="#333333", linestyle=style, label=label)
                for style, label in (("-", "S"), ("--", "N"))]
    fig.legend(handles=handles, loc="outside lower center", ncols=7, frameon=False)
    fig.savefig(EVIDENCE / "historical_learning_curves.png", dpi=160)
    plt.close(fig)


def local_delta():
    rows = read_table("paired_local_outcomes.csv")
    index = {(r["cohort"], int(r["end_budget"]), int(r["seed"])): float(r["delta_aulc_N_minus_S"]) for r in rows}
    values = [[index[cohort, end, seed] for seed in SEEDS] for cohort, end, _ in WINDOWS]
    limit = max(abs(value) for row in values for value in row)
    fig, ax = plt.subplots(figsize=(8.2, 5.0), layout="constrained")
    heatmap = ax.imshow(values, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
    ax.set_title("Historical paired development AULC", loc="left")
    ax.set_xticks(range(len(SEEDS)), labels=SEEDS)
    ax.set_yticks(range(len(WINDOWS)), labels=[name for _, _, name in WINDOWS])
    ax.set_xlabel("Seed")
    for row, vector in enumerate(values):
        for col, value in enumerate(vector):
            ax.text(col, row, f"{value:+.3f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > limit * 0.6 else "#252525")
    fig.colorbar(heatmap, ax=ax, label="N minus S or historical S replay")
    fig.savefig(EVIDENCE / "historical_paired_aulc.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    learning_curves()
    local_delta()
