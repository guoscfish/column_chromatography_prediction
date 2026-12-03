"""Export sealed V4 rounds, paired effects, true learning curves and costs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v2_20261127.audit_purellm import validation_response
from ..numerical_al_v2_20261127.summarize_local_response import features
from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from ..numerical_al_v3_long_horizon_20261129.phase_integrity import checked_array

from .frozen import CONFIG, assert_digest, read

PAIRS = {
    "A": {"common": (("fixed_ivr", "current_ivr"), ("facility_fixed", "core_set"))},
    "B": {"gradient_ivr32": (("fixed_ivr", "current_ivr"), ("facility_fixed", "current_ivr")),
          "core_set32": (("facility_fixed", "core_set"),)},
    "C": {"gradient_ivr32": (("residual_ivr", "current_ivr"), ("fusion_facility", "facility_fixed"))},
}
SCORE = "combined_normalized_rmse"


def standalone_costs(table):
    """Charge each selector the extraction that a standalone run would pay."""
    table = table.copy()
    originals = table.loc[table.gradient_extractions.eq(1)].groupby("gradient_key").gradient_bank_seconds.median()
    reuse = table.gradient_cache_reused
    independent = table.loc[reuse, "gradient_key"].map(originals)
    table["standalone_pipeline_seconds"] = table.pipeline_seconds
    table.loc[reuse, "standalone_pipeline_seconds"] += independent - table.loc[reuse, "gradient_bank_seconds"]
    return table


def summaries(table):
    summaries, paired = [], []
    for (phase, origin, method, seed), group in table.groupby(["phase", "origin", "method", "seed"]):
        group = group.sort_values("budget")
        start, end = group.budget.iloc[[0, -1]]
        if start == end or not np.array_equal(group.budget, np.arange(start, end + 1, CONFIG["batch_size"])):
            continue
        summary = {"phase": phase, "origin": origin, "method": method, "seed": seed, "start": start, "end": end,
                   "aulc": np.trapezoid(group[SCORE], group.budget) / (end - start),
                   "endpoint_nrmse": group[SCORE].iloc[-1],
                   "pipeline_seconds": group.standalone_pipeline_seconds.sum(min_count=len(group)),
                   "actual_shared_pipeline_seconds": group.pipeline_seconds.sum()}
        for value in CONFIG["decision"]["thresholds"]:
            crossing = group.loc[group[SCORE] <= value, "budget"]
            summary[f"first_at_{value}"] = crossing.min() if len(crossing) else None
        summaries.append(summary)
    by_seed = pd.DataFrame(summaries)
    for row in summaries:
        method, phase, origin = (row[k] for k in ("method", "phase", "origin"))
        for candidate, control in PAIRS.get(phase, {}).get(origin, ()):
            if method != candidate:
                continue
            reference = by_seed.loc[(by_seed.phase == phase) & (by_seed.origin == origin)
                                    & (by_seed.method == control) & (by_seed.seed == row["seed"])]
            if len(reference) != 1 or reference[["start", "end"]].iloc[0].tolist() != [row["start"], row["end"]]:
                continue
            reference = reference.iloc[0]
            result = {**row, "control": control}
            for key in ("aulc", "endpoint_nrmse", "pipeline_seconds"):
                result[f"control_{key}"] = reference[key]
                result[f"{key}_delta"] = row[key] - reference[key]
                result[f"{key}_relative_delta"] = (row[key] - reference[key]) / reference[key] if reference[key] else np.nan
            paired.append(result)
    return by_seed, pd.DataFrame(paired)


def plot_curves(table, output):
    groups = list(table.groupby(["phase", "origin"]))
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4), squeeze=False)
    for ((phase, origin), group), ax in zip(groups, axes[0], strict=True):
        for color, (method, subset) in enumerate(group.groupby("method")):
            counts = subset.groupby("budget").seed.nunique()
            whole = subset.loc[subset.budget.isin(counts[counts == len(CONFIG["seeds"])].index)]
            if not whole.empty:
                means = whole.groupby("budget")[SCORE].mean()
                ax.plot(means.index, means.values, marker="o", label=method, color=f"C{color}")
            pending = subset.loc[~subset.budget.isin(whole.budget)]
            for index, (_, individual) in enumerate(pending.groupby("seed")):
                individual = individual.sort_values("budget")
                label = f"{method} (individual seeds)" if index == 0 and whole.empty else None
                ax.plot(individual.budget, individual[SCORE], marker=".", alpha=.45, color=f"C{color}", label=label)
        ax.set(title=f"Phase {phase} / {origin}", xlabel="Acquired training labels", ylabel="Development NRMSE")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=170)
    plt.close(fig)
    cost = table.groupby(["phase", "origin", "method"])[["main_fit_seconds", "selection_seconds", "other_seconds"]].sum()
    independent = table.groupby(["phase", "origin", "method"]).standalone_pipeline_seconds.sum()
    observed = cost.sum(axis=1)
    cost["charge_for_reused_gradient_bank"] = (independent - observed).clip(lower=0)
    ax = cost.plot.bar(stacked=True, figsize=(max(8, len(cost) * .65), 4), ylabel="Seconds")
    ax.figure.tight_layout()
    ax.figure.savefig(output / "compute_cost.png", dpi=170)
    plt.close(ax.figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    round_rows, local_rows, ledger, roles = [], [], [], {}
    data = features()
    for root in sorted(args.run.glob("phase_*")):
        if not (root / "contract.json").is_file():
            continue
        plan = read(root / "contract.json")
        completed = root / "complete.json"
        done = read(completed) if completed.is_file() else None
        if done:
            assert_digest(root / "contract.json", done["contract_sha256"])
        phase_rows = []
        for route in sorted((root / "rounds").glob("*")):
            source = read(route / "source.json")
            for directory in sorted(route.glob("round_*")):
                path = directory / "fit_receipt.json"
                if not path.is_file():
                    continue
                fit = read(path)
                budget, seed, method = fit["active_labels"], fit["seed"], fit["method"]
                if fit["test_truth_access_count"]:
                    raise RuntimeError("invalid test access count in V4 output")
                if done and budget == plan["terminal_budget"]:
                    assert_digest(path, done["terminal_fit_receipts"][route.name])
                pick_path = directory / "selection_receipt.json"
                pick = read(pick_path) if pick_path.is_file() else None
                if pick:
                    assert_digest(path, pick["fit_receipt_sha256"])
                audit = pick["acquisition_contract"]["audit"] if pick else {}
                main = 0 if fit["reused_stage_a"] else fit["training_timing"]["training_validation_checkpoint_seconds"]
                selection = pick["elapsed_seconds"] if pick else 0
                fit_wall = 0 if fit["reused_stage_a"] else fit["fit_wall_seconds"]
                other = max(fit_wall - main, 0) + fit["diagnostic_wall_seconds"]
                identity = {"phase": plan["phase"], "gpu_uuid": plan["physical_gpu_uuid"],
                            "origin": source["source_origin"], "method": method, "seed": seed, "budget": budget}
                phase_rows.append({
                    **identity, **fit["validation"], "main_fits": int(not fit["reused_stage_a"]),
                    "auxiliary_fits": len(pick["auxiliary_fits"]) if pick else 0,
                    "gradient_extractions": int("gradient_backend" in audit and not audit["gradient_cache_reused"]),
                    "gradient_cache_reused": bool(audit.get("gradient_cache_reused", False)),
                    "gradient_bank_seconds": audit.get("gradient_bank_seconds", 0),
                    "gradient_key": "/".join(str(fit[key]) for key in ("labeled_ids_hash", "pool_ids_hash"))
                    + "/" + fit["fit"]["checkpoint_sha256"] if "gradient_backend" in audit else "",
                    "residual_proxy_fits": audit.get("residual_proxy", {}).get("folds", 0),
                    "main_fit_seconds": main, "selection_seconds": selection, "other_seconds": other,
                    "pipeline_seconds": main + selection + other, "checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
                    "fit_receipt_sha256": sha256_file(path), "outgoing_ids": json.dumps(pick["outgoing_ids"]) if pick else "",
                })
                if seed not in roles:
                    partition = formal_partition(seed)
                    ids = partition.loc[partition.role.eq("validation"), "sample_id"].tolist()
                    roles[seed] = RestrictedLabelStore(SOURCE_DATA, partition).reveal(ids, "initial_fit")
                validation = checked_array(directory, fit, "validation_indices")
                predictions = checked_array(directory, fit, "validation_predictions")
                for result in validation_response(data, validation, roles[seed], predictions[:, [1, 4]]):
                    local_rows.append({**identity, **result})
        status = read(root / "status.json") if (root / "status.json").is_file() else {}
        ledger.append({"phase": plan["phase"], "physical_gpu_uuid": plan["physical_gpu_uuid"],
                       "pid": status.get("pid"), "active": status.get("active"), "failures": status.get("failures", {}),
                       "expected_main_fits": plan["expected_main_fits"],
                       "completion_sha256": sha256_file(completed) if done else None,
                       **{key: sum(row[key] for row in phase_rows) for key in (
                           "main_fits", "auxiliary_fits", "gradient_extractions", "residual_proxy_fits",
                           "main_fit_seconds", "selection_seconds", "other_seconds")}})
        round_rows.extend(phase_rows)
    if not round_rows:
        raise RuntimeError("no sealed V4 rows to report")
    table = standalone_costs(pd.DataFrame(round_rows)).sort_values(["phase", "origin", "method", "seed", "budget"])
    table["next_observed_validation_gain"] = table.groupby(["phase", "origin", "method", "seed"])[SCORE].diff(-1)
    table.to_csv(args.output / "per_round.csv", index=False)
    pd.DataFrame(local_rows).to_csv(args.output / "validation_local_response.csv", index=False)
    by_seed, paired = summaries(table)
    by_seed.to_csv(args.output / "seed_summary.csv", index=False)
    paired.to_csv(args.output / "paired_differences.csv", index=False)
    atomic_json(args.output / "COMPUTE_LEDGER.json", {"phases": ledger, "test_truth_access_count": 0})
    plot_curves(table, args.output)


if __name__ == "__main__":
    main()
