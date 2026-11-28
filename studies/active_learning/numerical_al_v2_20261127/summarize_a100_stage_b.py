"""Verify same-device L813 branches and size only evidence-supported long runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .run_a100_stage_b import RULE, SEEDS, SETUP
from .states import STUDY
from .summarize_a100_stage_a import read_json, verify_windows
from .summarize_cuda_windows import METRIC


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--stage-a-decision", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    rules = read_json(RULE)
    prior = read_json(args.stage_a_decision)
    roster = (*SETUP["comparators"], *rules["stage_a_candidates"])
    contract = read_json(root / "queue_contract.json")
    status = read_json(root / "status.json")
    expected = {f"{arm}-{seed}" for arm in roster for seed in SEEDS}
    if (status["status"] != "COMPLETE" or status["completed"] != contract["worklist"]
            or set(status["completed"]) != expected or len(status["completed"]) != len(expected)
            or contract["frozen_config_sha256"] != sha256_file(STUDY / "FROZEN_CONFIG.json")
            or contract["stage_b_rules_sha256"] != sha256_file(RULE)
            or contract["a100_stage_a_decision_sha256"] != sha256_file(args.stage_a_decision)
            or prior["methods"] != rules["stage_a_candidates"] or prior["gpu_uuid"] != contract["gpu_uuid"]
            or contract["test_truth_access_count"] or status["main_fits"] != 45 or status["new_auxiliary_fits"] != 30
            or any((root / name).read_text().strip() != "0" for name in ("training_exit_code", "exit_code"))):
        raise RuntimeError("entire same-device Stage B and its audit must be complete")
    raw_path = root / "summary/validation_points.csv"
    raw = pd.read_csv(raw_path)
    verified = verify_windows(root, contract, raw, "B")
    local = root / "local_response"
    audit_path = local / "local_response_audit.json"
    audit = read_json(audit_path)
    costs = {arm: audit["total_cost_seconds"][arm] for arm in roster}
    if (len(raw) != 60 or audit["stage"] != "B" or audit["verified_window_round_receipts"] != verified
            or audit["test_truth_access_count"] or audit["frozen_config_sha256"] != contract["frozen_config_sha256"]
            or set(audit["methods_with_complete_audit"]) != set(roster)
            or any(not np.isfinite(value) or value <= 0 for value in costs.values())):
        raise RuntimeError("Stage B local response does not bind all 60 same-device validation points")
    for name, digest, count in (
        ("validation_local_response.csv", "response_sha256", 600),
        ("outgoing_batch_geometry.csv", "geometry_sha256", 225),
        ("window_round_mechanisms.csv", "window_round_mechanisms_sha256", 60),
    ):
        path = local / name
        if sha256_file(path) != audit[digest] or len(pd.read_csv(path)) != count:
            raise RuntimeError(f"Stage B audit table differs: {name}")
    timing = pd.read_csv(local / "window_round_mechanisms.csv")
    measured_total = (timing.main_fit_seconds + timing.acquisition_and_auxiliary_seconds.fillna(0)).groupby(timing.method).sum()
    if not np.allclose(measured_total, pd.Series(costs).sort_index(), rtol=0, atol=1e-6):
        raise RuntimeError("Stage B cost measures do not match their audit")
    points = raw.pivot(index=["method", "seed"], columns="budget", values=METRIC).sort_index()
    first, last = SETUP["budgets"][0], SETUP["budgets"][-1]
    aulc = np.trapezoid(points.to_numpy(), points.columns.to_numpy(), axis=1) / (last - first)
    pairs = pd.DataFrame({"nrmse_aulc": aulc, "final_nrmse": points[last]}, index=points.index)
    threshold = float(pairs.loc[rules["primary_comparator"], "final_nrmse"].mean())
    crosses = points.le(threshold)
    pairs["first_label_count_at_hybrid_threshold"] = crosses.idxmax(axis=1).where(crosses.any(axis=1))
    for comparator in SETUP["comparators"]:
        for metric in ("nrmse_aulc", "final_nrmse"):
            pairs[f"delta_{metric}_vs_{comparator}"] = pairs[metric] - pairs[metric].xs(comparator, level="method")
    summary = pairs.drop(columns="first_label_count_at_hybrid_threshold").groupby(level="method").mean()
    for comparator in SETUP["comparators"]:
        for metric in ("nrmse_aulc", "final_nrmse"):
            summary[f"improving_seeds_{metric}_vs_{comparator}"] = (
                pairs[f"delta_{metric}_vs_{comparator}"].lt(0).groupby(level="method").sum())
    summary["threshold_crossing_seeds"] = crosses.any(axis=1).groupby(level="method").sum()
    summary["cost_seconds"] = pd.Series(costs)
    summary = summary.sort_values(["delta_nrmse_aulc_vs_hybrid", "delta_final_nrmse_vs_hybrid", "cost_seconds"])
    gate = rules["stage_c_eligibility"]
    eligible = summary[(summary.delta_nrmse_aulc_vs_hybrid <= gate["max_mean_paired_aulc_delta_vs_hybrid"])
                       & (summary.delta_final_nrmse_vs_hybrid <= gate["max_mean_paired_final_nrmse_delta_vs_hybrid"])
                       & (summary.improving_seeds_nrmse_aulc_vs_hybrid >= gate["min_strict_aulc_improving_seeds"])]
    candidates = eligible.index.intersection(prior["methods"], sort=False).tolist()[:2]
    minutes_per_round = costs["gradient_ivr32"] / 15 / 60
    gross_fits = ((1485 - 333) // 32) * len(SEEDS)
    incremental_fits = ((1485 - 429) // 32) * len(SEEDS)
    pairs.to_csv(root / "same_card_pairs.csv")
    summary.to_csv(root / "method_summary.csv")
    atomic_json(root / "stage_c_proposal.json", {
        "evidence_result": "ELIGIBLE_PENDING_RESOURCES" if candidates else "NO_GO",
        "methods": candidates, "stage_c_started": False, "resource_authorization_required": True,
        "common_l909_hybrid_threshold": threshold, "test_truth_access_count": 0,
        "gradient_ivr_budget_at_measured_stage_b_pace": {
            "gross_main_fits": gross_fits, "gross_gradient_extractions": gross_fits,
            "auxiliary_fits": 0, "incremental_main_fits_with_verified_a100_stage_a_reuse": incremental_fits,
            "incremental_gradient_extractions_with_verified_a100_stage_a_reuse": incremental_fits,
            "gpu_hours_gross": round(gross_fits * minutes_per_round / 60, 2),
            "gpu_hours_incremental": round(incremental_fits * minutes_per_round / 60, 2),
            "billing": "GPU hours multiplied by the confirmed A100 hourly instance price; no A100 price receipt available.",
        },
        "frozen_rule_sha256": sha256_file(RULE), "stage_b_validation_sha256": sha256_file(raw_path),
        "stage_b_local_response_sha256": sha256_file(audit_path),
    })


if __name__ == "__main__":
    main()
