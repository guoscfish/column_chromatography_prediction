"""Verify one synchronized Task B report and apply its frozen decision rules."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


SEEDS = [157, 887, 2357, 6101, 12203]
METHODS = ["historical_replay", "current_ivr", "handoff_ivr", "handoff_random"]
CONTROLS = [method for method in METHODS if method != "handoff_ivr"]
TRAIN_TIMES = ["fit_wall_seconds", "training_validation_checkpoint_seconds", "diagnostic_wall_seconds"]
SELECTION_TIMES = ["gradient_bank_seconds", "selection_wall_seconds"]


def require(ok, error):
    if not ok:
        raise ValueError(error)


def paired_interval(column):
    values = column.to_numpy(float)
    require(len(values) == len(SEEDS) and np.isfinite(values).all(), "incomplete paired data")
    center = float(values.mean())
    halfspan = float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean": center, "wins": int(np.count_nonzero(values > 0)),
            "range": [float(values.min()), float(values.max())],
            "descriptive_95pct_paired_t_interval": [center - halfspan, center + halfspan]}


def strict_response(response, budget):
    selected = response[response.budget.eq(budget) & response.axis.isin(["EA_fraction", "V/ul"])
                        & response.method.isin(["handoff_ivr", "historical_replay"])]
    output = []
    for (axis, endpoint), group in selected.groupby(["axis", "endpoint"]):
        counts = group.pivot(index="seed", columns="method", values="strict_level_pairs").reindex(SEEDS)
        require(counts.notna().all().all() and counts.iloc[:, 0].equals(counts.iloc[:, 1]), "response support differs")
        mae = group.pivot(index="seed", columns="method", values="difference_mae_ml").reindex(SEEDS)
        paired = mae.dropna()
        sizes = counts.loc[paired.index, "historical_replay"]
        historical = float(paired.historical_replay.mean()) if len(paired) else None
        handoff = float(paired.handoff_ivr.mean()) if len(paired) else None
        relative = handoff / historical - 1 if historical else None
        output.append({"axis": axis, "endpoint": endpoint, "paired_seeds": len(paired),
                       "strict_pairs": int(sizes.sum()), "historical_mae_ml": historical,
                       "handoff_mae_ml": handoff, "relative_worsening": relative,
                       "within_5pct_margin": relative is not None and relative <= 0.05})
    require(len(output) == 4, "missing PE/EA or sample amount response axis")
    return output


def evaluate(folder, budget):
    status = json.loads((folder / "status_snapshot.json").read_text())
    require(status["synchronized_budget"] >= budget and status["test_truth_access_count"] == status["new_llm_calls"] == 0,
            "incomplete synchronized endpoint or unexpected access or calls")
    if budget == 813:
        require(status["status"] == "COMPLETE" and status["main_fits"] == 180, "L813 is not complete")
    expected = pd.MultiIndex.from_product([SEEDS, METHODS, range(525, budget + 1, 32)],
                                          names=["seed", "method", "budget"])
    fits = pd.read_csv(folder / "per_round.csv").query("budget <= @budget").set_index(expected.names).sort_index()
    require(fits.index.equals(expected.sort_values()), "unexpected seed, arm or budget support")
    terminal = fits.xs(budget, level="budget")
    select = fits[fits.index.get_level_values("budget") < budget]
    cost = fits.groupby("method")[["new_fit", *TRAIN_TIMES]].sum().join(
        select.groupby("method")[["new_bank", *SELECTION_TIMES]].sum())
    rounds = (budget - 525) // 32
    require(cost.new_fit.eq(5 * rounds).all(), "main fit count differs from the synchronized window")
    require(cost.new_bank.to_dict() == {method: (5 * rounds if method in ("current_ivr", "handoff_ivr") else 0)
                                        for method in METHODS}, "gradient bank count differs from the synchronized window")
    pairs = pd.read_csv(folder / "paired_aulc.csv").query("through_budget == @budget")
    comparisons = {}
    for control in CONTROLS:
        pair = pairs[pairs.control.eq(control)].sort_values("seed")
        require(pair.seed.tolist() == SEEDS, f"incomplete pairing versus {control}")
        worst = pair.loc[pair.endpoint_relative_worsening.idxmax()]
        comparisons[control] = {"local_aulc_improvement": paired_interval(pair.local_aulc_improvement),
                                "full_aulc_improvement": paired_interval(pair.full_aulc_improvement),
                                "mean_endpoint_relative_worsening": float(pair.endpoint_relative_worsening.mean()),
                                "worst_endpoint_seed": int(worst.seed),
                                "worst_endpoint_relative_worsening": float(worst.endpoint_relative_worsening)}
    historical = comparisons["historical_replay"]
    response = strict_response(pd.read_csv(folder / "condition_response.csv"), budget)
    gates = {"both_local_aulc_guards": all(comparisons[key]["local_aulc_improvement"]["mean"] >= 0.01
                                           and comparisons[key]["local_aulc_improvement"]["wins"] >= 4
                                           for key in ("historical_replay", "handoff_random")),
             "historical_endpoint_guard": historical["mean_endpoint_relative_worsening"] <= 0.01
             and historical["worst_endpoint_relative_worsening"] <= 0.03,
             "strict_response_guards": all(item["within_5pct_margin"] for item in response),
             "full_aulc_vs_current_ivr_guard": comparisons["current_ivr"]["full_aulc_improvement"]["mean"] > -0.01}
    return {"budget": budget, "local_window": [525, budget], "full_window": [333, budget],
            "formal_contract_evaluated": budget == 813, "formal_contract_passed": budget == 813 and all(gates.values()),
            "gates": gates, "comparisons": comparisons, "strict_response": response,
            "mean_endpoint_nrmse": terminal.groupby("method").combined_normalized_rmse.mean().to_dict(),
            "compute_by_arm": cost.to_dict("index"), "test_truth_access_count": status["test_truth_access_count"],
            "new_llm_calls": status["new_llm_calls"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--budget", type=int, choices=range(557, 814, 32), default=813)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.folder, args.budget), indent=2))


if __name__ == "__main__":
    main()
