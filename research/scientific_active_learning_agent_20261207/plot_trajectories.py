"""Plot observed development trajectories, with archived curves marked explicitly."""

import argparse
import csv
import json
from pathlib import Path

from .summary import SEEDS

STYLES = (
    ("H2", "current", "#365fa9", "-", "H2 · current"),
    ("N0", "current", "#ae4d25", "-", "N0 · current"),
    ("P0", "archived", "#466c5a", ":", "P0 · archive"),
)
PAID_STYLES = (
    ("P1", "current", "#7e42a1", "-", "P1 · PureLLM"),
    ("H1", "current", "#168579", "-", "H1 · fixed feedback"),
    ("A1", "current", "#ba3f69", "-", "A1 · adaptive agent"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verified-paid", type=Path, help="draw the observed paid trajectories at their sealed lengths")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with args.table.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    if not records:
        parser.error("the evaluation table is empty")
    styles = STYLES
    xticks = [333, 429, 525, 621, 653]
    title = "L333–653 | H2 and Current-U Gradient-IVR"
    if args.verified_paid:
        paid = json.loads(args.verified_paid.read_text())["paid_development_receipts"]
        beyond_anchor = [int(row["budget"]) for row in paid if int(row["budget"]) > 333]
        if not beyond_anchor:
            parser.error("the verified paid snapshot has no completed updates")
        maximum = max(beyond_anchor)
        records = [row for row in records if row["method"] in {"N0", "H2", "P0"}
                   and int(row["budget"]) <= maximum] + paid
        styles = STYLES + PAID_STYLES
        xticks = list(range(333, maximum + 1, 32))
        title = "Observed development learning curves | paid arms through verified fits"

    figure, grid = plt.subplots(2, 3, figsize=(11.6, 6.8), sharex=True, sharey=True, layout="constrained")
    legend_lines = {}
    for axis, seed in zip(grid.flat, SEEDS):
        for method, source, color, style, label in styles:
            points = sorted(
                (int(row["budget"]), float(row["combined_normalized_rmse"]))
                for row in records
                if (row["method"], row["provenance"], int(row["seed"])) == (method, source, seed)
            )
            if points and (not args.verified_paid or len(points) > 1):
                x, y = zip(*points)
                line, = axis.plot(x, y, color=color, linestyle=style,
                                  marker="o" if source == "current" else None, markersize=3)
                legend_lines.setdefault(label, line)
        axis.set_title(f"Seed {seed}")
        axis.set_xticks(xticks)
        axis.grid(alpha=0.22)
        axis.spines[["right", "top"]].set_visible(False)
    legend = grid.flat[-1]
    legend.axis("off")
    labels = [style[-1] for style in styles if style[-1] in legend_lines]
    legend.legend([legend_lines[label] for label in labels], labels, loc="center left", frameon=False)
    figure.supxlabel("Observed training labels")
    figure.supylabel("Development combined NRMSE")
    figure.suptitle(title)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=175, facecolor="white")


if __name__ == "__main__":
    main()
