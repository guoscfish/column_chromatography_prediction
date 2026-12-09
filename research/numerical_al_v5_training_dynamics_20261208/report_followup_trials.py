"""Verify the five sealed menus and compare their fresh-or-qualified cold-start outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "FOLLOWUP_FROZEN_CONFIG.json"
CONFIG = json.loads(CONFIG_PATH.read_text())
ARMS = CONFIG["candidate_menu"]
SEEDS = CONFIG["seeds"]
METRIC = "combined_normalized_rmse"
CONTROL = "current_ivr"


def read(path):
    return json.loads(path.read_text())


def bound(path, digest):
    if sha256_file(path) != digest:
        raise RuntimeError(f"Sealed artifact does not match {path}")
    return read(path)


def outcomes(root, guarded_scores=None):
    launch = read(root / "launch.json")
    stop = read(root / "complete.json")
    seal_path = root / "cohort_seal.json"
    cohort = bound(seal_path, stop["cohort_seal_sha256"])
    if (cohort["current_candidate_labels_read_during_selection"] or stop["test_truth_access"]
            or stop["paid_llm_calls"] or launch["new_paid_compute_instances"]
            or cohort["frozen_config_sha256"] != sha256_file(CONFIG_PATH)
            or launch["hashes"]["FOLLOWUP_FROZEN_CONFIG.json"] != cohort["frozen_config_sha256"]
            or cohort["ordered_seeds"] != SEEDS or list(stop["cases"]) != [str(i) for i in SEEDS]):
        raise RuntimeError("Invalid frozen cohort binding or label scope")
    guarded = read(guarded_scores) if guarded_scores else None
    if guarded and guarded["cohort_sha256"] != stop["cohort_seal_sha256"]:
        raise RuntimeError("Secondary scores refer to a different menu cohort")
    result_rows, rank_rows, physical_rows, strategy_rows = [], [], [], []
    for seed in SEEDS:
        case = root / f"seed_{seed}"
        case_stop = bound(case / "complete.json", stop["cases"][str(seed)])
        menu = bound(case / "menu.json", case_stop["menu_sha256"])
        if (case_stop["menu_sha256"] != cohort["menus"][str(seed)] or menu["seed"] != seed
                or menu["current_U_labels_read"] or menu["direct_risk_reference_labels_read"]
                or menu["sealed_test_label_access"] or case_stop["sealed_test_label_access"]):
            raise RuntimeError("Invalid per-state label or cohort binding")
        metrics = {}
        for arm in ARMS:
            record = bound(case / arm / "result.json", case_stop["arm_results"][arm])
            selected = menu["menu"][arm]
            if (record["menu_sha256"] != case_stop["menu_sha256"] or record["seed"] != seed
                    or record["choice"] != arm or selected["ids_sha256"] != stable_hash(selected["ids"])
                    or sha256_file(case / arm / "validation_predictions.npy") != record["validation_predictions_sha256"]):
                raise RuntimeError("Invalid actual-merit or ordered selection binding")
            if record["new_full_fits"]:
                reveal = read(case / arm / "reveal.json")
                if (reveal["test_truth_access_count"] or reveal["access"]["requested_rows"] != CONFIG["batch_size"]
                        or reveal["access"]["roles"] != "u0" or not reveal["access"]["acquisitions_frozen"]
                        or reveal["access"]["requested_ids_hash"] != ids_hash(selected["ids"])
                        or reveal["cohort_sha256"] != stop["cohort_seal_sha256"]
                        or reveal["menu_sha256"] != case_stop["menu_sha256"]
                        or reveal["selected_ids_sha256"] != selected["ids_sha256"]):
                    raise RuntimeError("Candidate was not revealed under the sealed cohort and menu")
            metrics[arm] = record[METRIC]
            result_rows.append({key: value for key, value in record.items() if key != "condition_response"}
                               | {"overlap_with_a0": selected["overlap_with_a0"]})
            physical_rows.extend({"seed": seed, "choice": arm, **r} for r in record["condition_response"])
        best_arm = min(metrics, key=metrics.get)
        for variant, ranking in menu["scenario"]["rankings"].items():
            gains = menu["scenario"]["scores"][variant]
            if ranking != sorted(ARMS, key=lambda arm: gains[arm]["gain"], reverse=True):
                raise RuntimeError("Scenario rankings do not reproduce sealed scores")
            pred = np.array([gains[arm]["gain"] for arm in ARMS])
            actual = -np.array([metrics[arm] for arm in ARMS])
            ranking_scores = {
                "seed": seed, "variant": variant,
                "spearman": spearmanr(pred, actual).statistic if np.ptp(pred) and np.ptp(actual) else None,
                "kendall": kendalltau(pred, actual).statistic if np.ptp(pred) and np.ptp(actual) else None,
                "max_proxy_gain": float(pred.max()), "min_proxy_gain": float(pred.min()),
            }
            rank_rows.append(ranking_scores)
        choices = {arm: arm for arm in ARMS}
        choices.update({f"scenario_{k}": order[0] for k, order in menu["scenario"]["rankings"].items()})
        if guarded:
            item = guarded["seed_results"][str(seed)]
            if item["refit_results_or_current_candidate_labels_read"]:
                raise RuntimeError("Secondary score used actual refit outcomes or current-U labels")
            choices["scenario_rolling_guarded"] = item["guarded_choice"]
        for method, chosen in choices.items():
            value = metrics[chosen]
            strategy_rows.append({"seed": seed, "strategy": method, "chosen_batch": chosen, "true_best_batch": best_arm,
                                  "hit_best": np.isclose(value, metrics[best_arm], rtol=0, atol=1e-10),
                                  "actual_nrmse": value, "delta_vs_a0": value - metrics[CONTROL],
                                  "regret_vs_menu_best": value - metrics[best_arm]})
    return map(pd.DataFrame, (result_rows, rank_rows, physical_rows, strategy_rows))


def draw(deltas, path):
    plot_order = ["contrast_ivr", "core_set", "random", "scenario_shrunken", "scenario_unscaled"]
    labels = ["Capped contrast-IVR", "Core-set", "Fixed random", "Scenario with shrinkage", "Scenario without shrinkage"]
    if deltas.strategy.eq("scenario_rolling_guarded").any():
        plot_order.append("scenario_rolling_guarded")
        labels.append("Rolling-weight fallback")
    fig, ax = plt.subplots(figsize=(7.8, 3.9), layout="constrained")
    ax.axvline(0, lw=1, color="#525a62")
    for y, method in enumerate(plot_order):
        values = deltas.loc[deltas.strategy.eq(method), "delta_vs_a0"].to_numpy()
        ax.scatter(values, y + np.linspace(-.16, .16, len(values)), s=33, color="#196760", alpha=.78)
        ax.scatter(values.mean(), y - .25, marker="D", s=48, color="#ae6931")
    ax.set(yticks=range(len(plot_order)), yticklabels=labels, ylim=(len(plot_order) - .51, -.55),
           xlabel="Paired Δ Combined NRMSE vs qualified Current-U A0",
           title="Five N0 L525 states · Change after true B32 cold refit")
    ax.grid(axis="x", alpha=.2)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirrored", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--secondary-guarded", type=Path)
    args = parser.parse_args()
    results, rankings, response, cases = outcomes(args.mirrored, args.secondary_guarded)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, values in (("frozen_arm_results", results), ("scenario_rank_metrics", rankings),
                         ("validation_condition_contrasts", response), ("strategy_by_seed", cases)):
        values.to_csv(args.output / f"{name}.csv", index=False)
    differences = cases.assign(improved=cases.delta_vs_a0.lt(-1e-10))
    summary = differences.groupby("strategy").agg(
        seeds=("seed", "size"), n_better_than_a0=("improved", "sum"), n_hit_menu_best=("hit_best", "sum"),
        mean_delta_vs_a0=("delta_vs_a0", "mean"), worst_delta_vs_a0=("delta_vs_a0", "max"),
        mean_regret=("regret_vs_menu_best", "mean"),
    )
    independent = differences.loc[differences.seed.ne(157)].groupby("strategy").agg(
        independent_mean_delta_vs_a0=("delta_vs_a0", "mean"),
        independent_wins=("improved", "sum"),
    )
    summary = summary.join(independent)
    summary["eligible_for_followup"] = (
        summary.mean_delta_vs_a0.le(-CONFIG["minimum_mean_improvement_for_followup"])
        & summary.n_better_than_a0.ge(CONFIG["minimum_improved_seeds"])
    )
    if "scenario_rolling_guarded" in summary.index:
        summary.loc["scenario_rolling_guarded", "eligible_for_followup"] = False
    summary.to_csv(args.output / "strategy_summary.csv")
    draw(cases, args.output / "paired_effects.png")
    print(summary.round(6).to_string())


if __name__ == "__main__":
    main()
