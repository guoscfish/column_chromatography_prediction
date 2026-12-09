"""Plot archived strict experimental contrasts and jointly observed compute costs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .archived_controls import METHODS, METRIC, ROOT, V3

V4 = ROOT / "studies/active_learning/numerical_al_v4_method_improvement_20261202/behavior"
AXES = {
    "EA_fraction": "PE/EA",
    "V/ul": "Sample volume",
    "Volume of loading solvent/ul": "Loading solvent volume",
    "loading solvent": "Loading solvent",
    "Flow mL/min": "Flow rate",
}
COLORS = ("#246b8a", "#9a4f16", "#8776a7", "#44826a", "#777777")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def behavior(frame, start, end):
    pairs = pd.read_csv(V4 / "strict_condition_pairs.csv")
    batches = pd.read_csv(V4 / "accepted_batch_ids.csv")
    keys = ["method", "seed", "active_labels"]
    eligible = frame[frame.method.isin(METHODS) & frame.active_labels.between(start, end - 32)]
    matches = eligible.merge(
        batches[keys + ["source_checkpoint_sha256", "ordered_ids", "ordered_ids_sha256"]],
        on=keys, validate="1:1",
    )
    if len(matches) != len(eligible) or not (matches.checkpoint_sha256 == matches.source_checkpoint_sha256).all():
        raise ValueError("Archived types disagree with V3 source checkpoint")
    for row in matches.itertuples():
        ids = json.loads(row.ordered_ids)
        canonical = json.dumps(ids, separators=(",", ":")).encode()
        if len(set(ids)) != 32 or hashlib.sha256(canonical).hexdigest() != row.ordered_ids_sha256:
            raise ValueError("Archived batch hash or length mismatch")
    keys_and_batch_hash = matches[keys + ["ordered_ids_sha256", "source_checkpoint_sha256"]]
    result = pairs.merge(keys_and_batch_hash, on=keys, validate="m:1")
    if set(result.axis) != set(AXES) or not result.groupby(keys).size().eq(len(AXES)).all():
        raise ValueError("Incomplete strict axis counts")
    result["strict_pairs"] = result.batch_internal_pairs + result.batch_to_L_pairs
    return result


def pairs_figure(rows, dest):
    counts = rows.groupby(["method", "axis"]).strict_pairs.sum().unstack().reindex(METHODS)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True, width_ratios=[1, 1.15], layout="constrained")
    y = np.arange(len(METHODS))
    bottom = np.zeros(len(y))
    for i, (axis, label) in enumerate(AXES.items()):
        values = counts[axis].to_numpy() / 50
        a.barh(y, values, left=bottom, color=COLORS[i], label=label)
        bottom += values
        if i > 0:
            b.scatter(values, y + (i - 2.5) * 0.12, color=COLORS[i], label=label, s=29)
    a.set_yticks(y, [item[0] for item in METHODS.values()])
    a.invert_yaxis()
    a.set_xlabel("All strict pairs per B32")
    b.set_xlabel("Non-PE/EA strict pairs per B32")
    b.legend(loc="upper center", bbox_to_anchor=(0.49, -0.13), ncol=2, frameon=False, fontsize=8)
    a.legend(handles=[a.get_legend_handles_labels()[0][0]], frameon=False, loc="upper center",
             bbox_to_anchor=(0.5, -0.13), fontsize=8)
    fig.suptitle("Archived experiment types · 50 batches per method, L333→653")
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def cost(frame):
    batches = pd.read_csv(V3.parent / "batches.csv")
    keys = ["method", "seed", "active_labels"]
    chosen = batches[batches.active_labels.between(429, 621)].copy()
    chosen.active_labels += 32
    successor = frame[frame.active_labels.between(461, 653)]
    accounted = chosen.merge(successor, on=keys, validate="1:1")
    if len(accounted) != len(successor) or not accounted.groupby(["method", "seed"]).size().eq(7).all():
        raise ValueError("Unexpected shared acquisition/training coverage")
    accounted["active_labels_before"] = accounted.active_labels - 32
    accounted["accounted_seconds"] = accounted.acquisition_wall_seconds + accounted.main_fit_seconds
    close = []
    for (method, seed), fit in frame[frame.active_labels.between(429, 653)].groupby(["method", "seed"]):
        fit = fit.sort_values("active_labels")
        close.append({"method": method, "seed": seed, "window_aulc": np.trapezoid(fit[METRIC], fit.active_labels)/224})
    grouped = accounted.groupby(["method", "seed"], as_index=False)[
        ["accounted_seconds", "acquisition_wall_seconds", "main_fit_seconds", "auxiliary_fit_seconds"]
    ].sum().merge(pd.DataFrame(close), on=["method", "seed"], validate="1:1")
    return accounted.drop(columns="outgoing_ids"), grouped


def cost_figure(group, dest):
    fig, ax = plt.subplots(figsize=(7.4, 4.6), layout="constrained")
    for method, (name, color) in METHODS.items():
        rows = group[group.method == method]
        x, y = rows.accounted_seconds / 60, rows.window_aulc
        ax.scatter(x, y, color=color, alpha=0.35, s=23)
        ax.scatter(x.mean(), y.mean(), color=color, s=65, marker="D", label=name)
    ax.set_xlabel("Acquisition + main training time per seed (minutes)")
    ax.set_ylabel("Normalized AULC, L429–653")
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 40, 50], ["5", "10", "20", "40", "50"])
    ax.grid(alpha=0.18)
    ax.legend(title="Five-seed means", loc="upper right", frameon=False, ncol=2, fontsize=8)
    ax.set_title("Archived A100 cost versus sample efficiency")
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(V3)
    beh = behavior(frame, 333, 653)
    accounted, grouped = cost(frame)
    frames = {"strict_experiment_pairs.csv": beh, "cost_per_round.csv": accounted, "cost_per_seed.csv": grouped}
    for name, table in frames.items():
        table.to_csv(args.output / name, index=False)
    figure_names = ("experiment_type_distribution.png", "cost_vs_sample_efficiency.png")
    pairs_figure(beh, args.output / figure_names[0])
    cost_figure(grouped, args.output / figure_names[1])
    receipt = {
        "input_sha256": {str(path.relative_to(ROOT)): sha(path) for path in (
            V3, V3.parent / "batches.csv", V4 / "strict_condition_pairs.csv", V4 / "accepted_batch_ids.csv"
        )},
        "output_sha256": {name: sha(args.output / name) for name in (*frames, *figure_names)},
        "experiment_type_axis_records": len(beh), "archived_cost_records": len(accounted), "new_fits": 0,
    }
    (args.output / "behavior_cost_run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
