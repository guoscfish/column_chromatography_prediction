"""Export tables and figures from the CPU replay receipts."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .frozen import CONFIG, STUDY, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tables = {key: [] for key in ("states", "batches", "pairs", "shift", "posterior", "reference_spectra")}
    sealed = {}
    config_digest = sha256_file(STUDY / "FROZEN_CONFIG.json")
    for seed in CONFIG["seeds"]:
        file = args.receipts / f"seed_{seed}.json"
        record = read(file)
        if (record["seed"] != seed or record["frozen_config_sha256"] != config_digest
                or any(record[key] for key in ("new_qgeognn_fits", "new_label_reveals", "test_truth_access_count"))):
            raise RuntimeError("frozen replay receipt differs from the experimental contract")
        sealed[str(seed)] = sha256_file(file)
        for name, rows in tables.items():
            rows.extend(record[name])
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        table = pd.json_normalize(rows)
        for column in table.columns:
            if table[column].map(lambda value: isinstance(value, (tuple, list, dict))).any():
                table[column] = table[column].map(lambda value: json.dumps(value, ensure_ascii=False)
                                                  if isinstance(value, (tuple, list, dict)) else value)
        table.to_csv(args.output / f"frozen_{name}.csv", index=False)
    states = pd.json_normalize(tables["states"])
    ref = states.loc[states.source_method == "gradient_ivr32"].copy()
    for target, first, latter in (
        ("current_reference", "current_batch_current_reference", "fixed_batch_current_reference"),
        ("fixed_reference", "current_batch_fixed_reference", "fixed_batch_fixed_reference"),
    ):
        ref[f"risk_reduction_{target}_pct"] = 100 * (
            1 - ref[f"cross_risk.{latter}"] / ref[f"cross_risk.{first}"]
        )
    ref.to_csv(args.output / "fixed_ivr_risk.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, field, label in zip(
            axes, ("singleton_spearman", "batch_overlap", "risk_reduction_fixed_reference_pct"),
            ("Singleton Spearman", "B32 intersection", "Fixed-target risk reduction vs Current-U (%)"), strict=True):
        for seed, group in ref.groupby("seed"):
            ax.plot(group.budget, group[field], alpha=.75, marker="o", label=seed)
        ax.set(xlabel="Acquired training labels", ylabel=label, xticks=CONFIG["frozen_budgets"])
        ax.tick_params(axis="x", labelrotation=25)
    axes[0].legend(title="Seed", fontsize=7)
    fig.tight_layout()
    fig.savefig(args.output / "fixed_ivr_rank_overlap_risk.png", dpi=180)
    plt.close(fig)

    medians = ref.groupby("budget")[["batch_overlap", "batch_jaccard", "singleton_spearman",
                                    "moment_difference_frobenius", "risk_reduction_current_reference_pct",
                                    "risk_reduction_fixed_reference_pct"]].median()
    medians.to_csv(args.output / "fixed_ivr_five_seed_medians.csv")
    pick = pd.DataFrame(tables["batches"])
    target = pick.loc[(pick.source_method == "core_set32") & (pick.selector.isin(["core_set", "facility_fixed"]))]
    comparison = target.pivot(index=["seed", "budget"], columns="selector", values=[
        "latent_current_u_after_mean", "latent_current_u_after_max", "outlier_fraction_at_pool_p95",
    ])
    for metric in ("latent_current_u_after_mean", "latent_current_u_after_max", "outlier_fraction_at_pool_p95"):
        comparison[(metric, "fl_minus_core")] = comparison[(metric, "facility_fixed")] - comparison[(metric, "core_set")]
    comparison.to_csv(args.output / "facility_vs_core.csv")
    atomic_json(args.output / "frozen_receipt.json", {
        "frozen_config_sha256": config_digest, "input_receipts_sha256": sealed,
        "states": len(states), "baseline_exact_states": int(states.baseline_exact.sum()),
        "facility_identical_B32_states": int((states.facility_batch_overlap == CONFIG["batch_size"]).sum()),
        "new_qgeognn_fits": 0, "new_label_reveals": 0, "test_truth_access_count": 0,
        "measured_cpu_state_seconds": float(np.sum(states.wall_seconds)),
        "selector_batches": len(pick),
    })


if __name__ == "__main__":
    main()
