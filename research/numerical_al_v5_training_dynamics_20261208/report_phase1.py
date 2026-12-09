"""Aggregate sealed same-state V5 outcomes and condition contrasts."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.qgeognn_al.artifacts import sha256_file

from . import offline_adam as a

METRIC = "combined_normalized_rmse"
A0 = "replay_best_512"
TRAJECTORY = ("trajectory_kernel", "trajectory_marginal")


def read(path):
    return json.loads(path.read_text())


def summarize_frozen_pairs(paired, output):
    pilot_seed = read(Path(__file__).with_name("FROZEN_CONFIG.json"))["mechanism_pilot_seed"]
    independent_seeds = read(Path(__file__).with_name("CONTINUATION_GATE.json"))["independent_phase1_seeds"]
    effects = paired.loc[paired.method.isin(TRAJECTORY)].dropna(subset=["candidate_minus_same_device_best"])
    delta = "candidate_minus_same_device_best"
    output_rows = []
    for cohort, sample in (("all", effects), ("independent", effects.loc[effects.seed.isin(independent_seeds)])):
        for method, rows in sample.groupby("method"):
            for origin, cell in (("pooled", rows), *(rows.groupby("source_budget"))):
                values = cell[delta]
                worst = cell.loc[values.idxmax()]
                output_rows.append({"cohort": cohort, "method": method, "source_budget": origin,
                                    "cells": len(cell), "improved_cells": int(values.lt(0).sum()),
                                    "mean_nrmse_delta": float(values.mean()), "median_nrmse_delta": float(values.median()),
                                    "worst_paired_nrmse_delta": float(worst[delta]), "worst_seed": worst.seed,
                                    "worst_source_budget": worst.source_budget,
                                    "mean_delta_vs_archive_n0": cell.candidate_minus_archived_n0.mean(),
                                    "median_overlap_with_matched_a0": cell.overlap_with_replay_best.median()})
    pd.DataFrame(output_rows).to_csv(output / "cohort_summary.csv", index=False)

    labels = {TRAJECTORY[0]: "A1 · Kernel fusion", TRAJECTORY[1]: "A2 · Marginal fusion"}
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.6), sharey=True, sharex=True, layout="constrained")
    contexts = sorted(effects.source_budget.unique())
    for ax, method in zip(axes, TRAJECTORY):
        results = effects.loc[effects.method.eq(method)]
        for y, budget in enumerate(contexts):
            part = results.loc[results.source_budget.eq(budget)].sort_values("seed")
            offset = np.linspace(-.14, .14, len(part))
            for seed, value, shift in zip(part.seed, part[delta], offset):
                pilot = seed == pilot_seed
                ax.scatter(value, y + shift, s=46, facecolors="none" if pilot else "#17665f",
                           edgecolors="#3e4652" if pilot else "#17665f", zorder=3)
            independent = part.loc[part.seed.isin(independent_seeds), delta]
            if len(independent):
                ax.scatter(independent.mean(), y - .29, marker="D", s=49, color="#ae6931", zorder=4)
        ax.axvline(0, color="#575d61", lw=1)
        ax.set(title=labels[method], xlabel="Paired change in Combined NRMSE",
               yticks=range(len(contexts)), yticklabels=[f"L{b}" for b in contexts],
               ylim=(len(contexts) - .46, -.62))
        ax.grid(axis="x", alpha=.18)
    fig.suptitle("Frozen-state cold refits vs matched A0\nOpen dot: pilot · Diamond: independent mean",
                 fontsize=12)
    fig.savefig(output / "phase1_paired_effects.png", dpi=165)
    plt.close(fig)


def compare_proxy_and_cold_fit(paired, output):
    decisions = []
    for (seed, budget), rows in paired.groupby(["seed", "source_budget"]):
        for left, right in combinations(rows.itertuples(index=False), 2):
            proxy_delta = left.matched_a0_proxy_gain - right.matched_a0_proxy_gain
            actual_delta = left.candidate_combined_normalized_rmse - right.candidate_combined_normalized_rmse
            tied = np.isclose(proxy_delta, 0, atol=1e-8, rtol=0) or np.isclose(actual_delta, 0, atol=1e-8, rtol=0)
            decisions.append({
                "seed": seed, "source_budget": budget, "left": left.method, "right": right.method,
                "left_minus_right_proxy_gain": proxy_delta, "left_minus_right_cold_nrmse": actual_delta,
                "agreement": "tied" if tied else ("same" if proxy_delta * actual_delta < 0 else "opposed"),
            })
    pd.DataFrame(decisions).to_csv(output / "within_state_proxy_agreement.csv", index=False)


def analyze(root, output):
    summary, kernels, responses = [], [], []
    strict = pd.read_csv(a.EVIDENCE / "linearization_strict_pairs.csv.gz")
    for directory in sorted(root.glob("seed_*/L*")):
        sealed = directory / "sealed_menu.json"
        if not sealed.exists():
            continue
        menu = read(sealed)
        seed, budget = menu["seed"], menu["budget"]
        proof = read(directory / "parity.json")
        if (directory / "complete.json").is_file():
            complete = read(directory / "complete.json")
            if complete["sealed_menu_sha256"] != sha256_file(sealed):
                raise RuntimeError("Candidate menu integrity differs from completion receipt")
        for stage, facts in zip(menu["stages"], menu["diagnostics"]):
            kernels.append({"seed": seed, "budget": budget, "stage": stage, **facts})
        partition = a.seq._partition(seed)
        validation_ids = partition.loc[partition.role.eq("validation"), "sample_id"].tolist()
        # The strict development contrast lists were defined before V5. They are used only here.
        pairs = strict.loc[strict.seed.eq(seed) & strict.study.eq("Numerical V4") & strict.arm.eq("current_ivr")]
        matched_reference = read(directory / "replay_best_512/result.json") if (
            directory / "replay_best_512/result.json").is_file() else None
        for method in ("trajectory_kernel", "trajectory_marginal", "replay_best_512"):
            arm = directory / method
            receipt_path = arm / "result.json"
            if not receipt_path.is_file():
                continue
            record = read(receipt_path)
            pred_path = arm / "validation_predictions.npy"
            if sha256_file(pred_path) != record["predictions_sha256"]:
                raise RuntimeError(f"Invalid predictions {pred_path}")
            criterion = {f"{name}_{key}": values[key] for name, values in (
                ("archived_n0", record["current_U"]), ("candidate", record["candidate"]), ("replay_start", record["start"]),
            ) for key in (METRIC, "V1_rmse", "V2_rmse", "V1_r2", "V2_r2")}
            phase1_scores = {}
            for variant in (method, "replay_best_512"):
                path = directory / f"singleton_{variant}.npy"
                if sha256_file(path) != menu["selected"][variant]["singleton_sha256"]:
                    raise RuntimeError("Singleton score checksum mismatch")
                phase1_scores[variant] = np.load(path, allow_pickle=False)
            overlap = len(set(menu["selected"][method]["ids"]) & set(menu["selected"]["replay_best_512"]["ids"]))
            summary.append({
                "seed": seed, "source_budget": budget, "method": method,
                "candidate_minus_archived_n0": record["candidate"][METRIC] - record["current_U"][METRIC],
                "candidate_minus_same_device_best": None if matched_reference is None else (
                    record["candidate"][METRIC] - matched_reference["candidate"][METRIC]),
                "overlap_with_archived_n0": record["a0_overlap"], "overlap_with_replay_best": overlap,
                "singleton_rank_spearman_with_replay_best": spearmanr(
                    phase1_scores[method], phase1_scores["replay_best_512"]).statistic,
                "training_seconds": record["training_seconds"], "new_full_fits": record["new_full_fits"],
                "extraction_seconds_worked_for_this_state": sum(bank["seconds"] for bank in menu["bank_audit"]),
                "selector_seconds": menu["selected"][method]["audit"]["elapsed_seconds"],
                "matched_a0_proxy_gain": menu["a0_risk"]["initial_risk"] - menu["selected"][method]["a0_proxy_final_risk"],
                "historical_refit_sensitivity_passed": proof["historical_refit_threshold_sensitivity"]["passed"],
                "sketch_backend": menu["bank_audit"][0]["backend"]["engine"], **criterion,
            })
            predictions = pd.DataFrame(np.load(pred_path, allow_pickle=False)[:, (1, 4)], index=validation_ids,
                                       columns=["V1", "V2"])
            for row in pairs.itertuples(index=False):
                actual = row.observed_contrast_ml
                cur = (predictions.loc[row.right_ids.split("|"), row.endpoint].mean()
                       - predictions.loc[row.left_ids.split("|"), row.endpoint].mean())
                responses.append({"seed": seed, "source_budget": budget, "method": method,
                                  "axis": row.axis, "endpoint": row.endpoint, "left_ids": row.left_ids,
                                  "right_ids": row.right_ids, "observed_contrast_ml": actual,
                                  "estimated_contrast_ml": cur, "error_ml": actual - cur})
    output.mkdir(parents=True, exist_ok=True)
    frames = {name: pd.DataFrame(values) for name, values in (
        ("phase1_paired", summary), ("kernel_drift", kernels), ("condition_response", responses))}
    for name, frame in frames.items():
        if not frame.empty:
            frame.to_csv(output / f"{name}.csv", index=False)
    if summary:
        summarize_frozen_pairs(frames["phase1_paired"], output)
        compare_proxy_and_cold_fit(frames["phase1_paired"], output)
    kernel = frames["kernel_drift"]
    if not kernel.empty:
        order = ["epoch_10", "epoch_30", "epoch_80", "best"]
        fig, ax = plt.subplots(figsize=(7.6, 4), layout="constrained")
        for i, ((seed, budget), rows) in enumerate(kernel.groupby(["seed", "budget"])):
            ax.plot(range(4), rows.set_index("stage").loc[order, "cka_to_best"], marker="o", ms=3.5,
                    label=f"{seed}, L{budget}", color=plt.get_cmap("tab10")(i))
        ax.set(xticks=range(4), xticklabels=["Epoch 10", "Epoch 30", "Epoch 80", "Best"],
               ylabel="Centered alignment to best kernel", title="Within-fit gradient-kernel drift")
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        fig.savefig(output / "kernel_drift.png", dpi=160)
        plt.close(fig)
    response = frames["condition_response"]
    if not response.empty:
        response["squared_error_ml2"] = response.error_ml**2
        aggregate = response.groupby(["seed", "source_budget", "axis", "endpoint", "method"]).agg(
            pairs=("error_ml", "size"), mse_ml2=("squared_error_ml2", "mean"),
        )
        aggregate.assign(rmse_ml=np.sqrt(aggregate.mse_ml2)).to_csv(output / "condition_response_summary.csv")
    return len(summary), len(kernels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirrored-phase1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print("Sealed outcomes and kernel stage records", analyze(args.mirrored_phase1, args.output))


if __name__ == "__main__":
    main()
