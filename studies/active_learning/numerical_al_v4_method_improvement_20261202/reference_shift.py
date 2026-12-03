"""Plot historical U0-to-U drift using sealed ordered selection IDs and metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v2_20261127.summarize_local_response import features
from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from .frozen import covariate_shift
from .history import BUDGETS, V3, read_v3

STUDY = Path(__file__).resolve().parent
METHODS = {"gradient_ivr32": ("Gradient-IVR", "#147c80"), "core_set32": ("Core-set", "#c14f24")}
FIELDS = {"canonical_smiles": "Molecule identity", "EA_fraction": "EA fraction", "V/ul": "Sample volume",
          "Volume of loading solvent/ul": "Loading-solvent volume", "loading solvent": "Loading-solvent category"}


def reconstructed_shift(seeds, budgets):
    data_digest = sha256_file(SOURCE_DATA)
    if data_digest != json.loads((V3 / "FROZEN_CONFIG.json").read_text())["source_data_sha256"]:
        raise RuntimeError("canonical covariate source does not match V3")
    frame = features()
    frame["loading solvent"] = frame["loading solvent"].fillna("").str.strip().str.casefold()
    ids = frame.sample_id.to_numpy()
    by_id = {identity: i for i, identity in enumerate(ids)}
    _, selections, _ = read_v3()
    records = []
    for seed in seeds:
        partition = formal_partition(seed)
        if partition.sample_id.tolist() != ids.tolist():
            raise RuntimeError(f"seed {seed} split does not match canonical data")
        original = partition.loc[partition.role.eq("u0"), "canonical_index"].to_numpy(int)
        for method in METHODS:
            pool = original.copy()
            for budget in BUDGETS[:-1]:
                if len(pool) + budget != 3330:
                    raise RuntimeError(f"invalid reconstructed pool for {method}, {seed}, L{budget}")
                if budget in budgets:
                    for row in covariate_shift(frame, pool, original):
                        records.append({"source_method": method, "seed": seed, "budget": budget,
                                        "current_pool_rows": len(pool), "fixed_reference_rows": len(original),
                                        "current_pool_ids_ordered_hash": stable_hash(ids[pool].tolist()), **row})
                selected = json.loads(selections[(method, seed, budget)]["outgoing_ids"])
                indices = np.asarray([by_id[identity] for identity in selected])
                if len(indices) != 32 or len(set(indices)) != 32 or not np.isin(indices, pool).all():
                    raise RuntimeError(f"illegal archived selection for {method}, {seed}, L{budget}")
                pool = pool[~np.isin(pool, indices)]
    return pd.DataFrame(records)


def plot_shift(records, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    figure, axes = plt.subplots(2, 3, figsize=(10.8, 6.9), sharex=True, sharey=True)
    for axis, (field, title) in zip(axes.flat, FIELDS.items()):
        target = records[records.covariate.eq(field)]
        for method, (_, color) in METHODS.items():
            points = target[target.source_method.eq(method)]
            for _, trajectory in points.groupby("seed"):
                axis.plot(trajectory.budget, trajectory.total_variation, color=color, alpha=.18, linewidth=1)
            median = points.groupby("budget").total_variation.median()
            axis.plot(median.index, median, color=color, linewidth=2, marker="o", markersize=4)
        axis.set_title(title, loc="left", fontsize=10, weight="bold")
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.grid(axis="y", color="#e6e9ed", linewidth=.75)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xticks(sorted(records.budget.unique()))
        axis.set_ylim(bottom=0)
    axes[1, 2].set_axis_off()
    handles = [Line2D([0], [0], color=color, marker="o", linewidth=2, label=label)
               for label, color in METHODS.values()]
    axes[1, 2].legend(handles=handles, loc="center", frameon=False, title="Five-seed median")
    figure.suptitle("Acquisition changes the candidate distribution", x=.09, ha="left", fontsize=15, weight="bold")
    figure.supxlabel("Labeled experiments", y=.035, fontsize=10)
    figure.supylabel("Total variation from initial pool", x=.025, fontsize=10)
    figure.tight_layout(rect=(.045, .06, 1, .93), pad=1.4)
    figure.savefig(path, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads((STUDY / "FROZEN_CONFIG.json").read_text())
    records = reconstructed_shift(config["seeds"], config["frozen_budgets"])
    args.output.mkdir(parents=True, exist_ok=True)
    table = args.output / "reference_distribution_shift.csv"
    image = args.output / "reference_distribution_shift.png"
    records.to_csv(table, index=False)
    plot_shift(records, image)
    atomic_json(args.output / "reference_distribution_shift.receipt.json", {
        "frozen_states": len(records) // len(FIELDS), "covariates": len(FIELDS),
        "content": "Total variation of exact observed levels vs initial U0; solvent category stripped and casefolded",
        "model_fits": 0, "new_label_reveals": 0, "test_truth_access_count": 0,
        "outputs_sha256": {path.name: sha256_file(path) for path in (table, image)},
    })
