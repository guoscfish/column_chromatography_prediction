"""Summarize sealed sequential windows without reading test values."""

from __future__ import annotations

import argparse
from functools import cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .states import CONFIG, STUDY, archive_record

METRIC = "combined_normalized_rmse"
SEEDS = CONFIG["stage_a"]["seeds"]


@cache
def reference_round(stage, seed):
    setup = CONFIG[f"stage_{stage.lower()}"]
    return archive_record(seed, setup["source_arm"], f"round_{setup['source_round']:02d}/contract.json")


def read_window(root, stage, method, seed):
    path = root / f"{method}-{seed}"
    if not (path / "completed.json").exists():
        return None
    setup = CONFIG[f"stage_{stage.lower()}"]
    contract = seq._json(path / "run_contract.json")
    config_hash = sha256_file(STUDY / "FROZEN_CONFIG.json")
    if (contract["seed"], contract["method"], contract["stage"], contract["protocol_sha256"]) != (
        seed, method, stage, config_hash,
    ):
        raise RuntimeError(f"run contract mismatches window: {path}")
    anchor = reference_round(stage, seed)
    if (contract["budgets"] != setup["budgets"] or contract["test_label_access_count"] != 0
            or contract["source_round_hash"] != stable_hash(anchor)
            or contract["source_checkpoint_sha256"] != anchor["checkpoint_sha256"]
            or contract["training"] != anchor["input"]["training_config"]):
        raise RuntimeError(f"window source state, training or schedule changed: {path}")
    run = seq._json(path / "completed.json")
    if (run["main_fits"] != len(setup["budgets"]) - 1
            or any("test" in row["roles"].split("+") for row in run["label_access_audit"])):
        raise RuntimeError(f"incomplete or incompatible window: {path}")
    rows = []
    for j, budget in enumerate(setup["budgets"], setup["source_round"]):
        directory = path / f"round_{j:02d}"
        round_path = directory / "round_receipt.json"
        record = seq._json(round_path)
        if (record["seed"], record["method"], record["stage"], record["active_labels"],
            record["test_truth_access_count"]) != (seed, method, stage, budget, 0):
            raise RuntimeError(f"round identity differs from frozen window: {round_path}")
        seq._assert_protected(directory, record["files"])
        if (j == setup["source_round"] and
                (record["fit"] != anchor or record["labeled_ids_hash"] != anchor["input"]["L_t_ids_hash"]
                 or record["pool_ids_hash"] != anchor["input"]["U_t_ids_hash"])):
            raise RuntimeError(f"initial fit or membership differs from the frozen archive: {round_path}")
        rows.append({"method": method, "seed": seed, "budget": budget, **record["validation"],
                     "stage": stage, "source": "new_cuda", "round_receipt_sha256": sha256_file(round_path)})
    return rows


def summarize(raw, stage):
    budgets = CONFIG[f"stage_{stage.lower()}"]["budgets"]
    reference = raw[(raw.method == "random") & (raw.budget == budgets[-1])]
    threshold = reference[METRIC].mean() if stage == "A" else np.nan
    windows = []
    for (method, seed), sub in raw.groupby(["method", "seed"], sort=False):
        sub = sub.sort_values("budget")
        if sub.budget.tolist() != budgets or not np.isfinite(sub[METRIC]).all():
            raise RuntimeError("curve does not contain all preregistered budget points")
        hit = sub.loc[sub[METRIC] <= threshold, "budget"]
        crossing = "not_defined" if not np.isfinite(threshold) else "right_censored" if hit.empty else "observed"
        windows.append({"method": method, "seed": seed, "nrmse_aulc": np.trapezoid(sub[METRIC], sub.budget) /
                        (budgets[-1] - budgets[0]), "final_nrmse": sub[METRIC].iloc[-1],
                        "common_threshold_nrmse": threshold, "first_label_count_at_threshold": hit.min(),
                        "threshold_crossing_status": crossing})
    totals = pd.DataFrame(windows)
    paired = totals.merge(totals[totals.method == "hybrid"][["seed", "nrmse_aulc", "final_nrmse"]],
                          on="seed", suffixes=("", "_hybrid"), validate="many_to_one")
    for key in ("nrmse_aulc", "final_nrmse"):
        paired[f"delta_{key}"] = paired[key] - paired[f"{key}_hybrid"]
    return totals, paired


def window_receipts(rows):
    return [row["round_receipt_sha256"] for row in rows]


def verify_local_response(path, expected_windows, candidates):
    response = json.loads(path.read_text())
    config_hash = sha256_file(STUDY / "FROZEN_CONFIG.json")
    if (response.get("stage") != "A" or response.get("frozen_config_sha256") != config_hash
            or response.get("test_truth_access_count") != 0):
        raise RuntimeError("local response audit differs from this frozen validation-only Stage A")
    for name, key in (
        ("validation_local_response.csv", "response_sha256"),
        ("outgoing_batch_geometry.csv", "geometry_sha256"),
        ("window_round_mechanisms.csv", "window_round_mechanisms_sha256"),
    ):
        artifact = path.parent / name
        if not artifact.is_file() or sha256_file(artifact) != response.get(key):
            raise RuntimeError(f"local response audit misses verified artifact: {artifact}")
    if response.get("verified_window_round_receipts") != expected_windows:
        return None
    if (set(response.get("methods_with_complete_audit", [])) != set(candidates)
            or set(response.get("total_cost_seconds", {})) != set(candidates)
            or any(not np.isfinite(cost) or cost <= 0 for cost in response["total_cost_seconds"].values())):
        raise RuntimeError("local response audit does not cover every five-seed Stage A arm with a real cost")
    return response


def advancement_result(status_rows, local_response, expected_windows, paired, candidates):
    expected = {(method, seed) for method in candidates for seed in SEEDS}
    finished = {(row["method"], row["seed"]) for row in status_rows if row["status"] == "COMPLETE"}
    if finished != expected:
        return "PENDING", "stage_a_windows_incomplete", []
    if local_response is None:
        return "PENDING", "complete_local_response_audit_required", []
    response = verify_local_response(local_response, expected_windows, candidates)
    if response is None:
        return "PENDING", "local_response_audit_window_receipts_changed", []
    approved = []
    for method in candidates:
        arm = paired[paired.method == method]
        if (set(arm.seed) != set(SEEDS)
                or arm.delta_nrmse_aulc.mean() > 0 or arm.delta_final_nrmse.mean() > 0
                or (arm.delta_nrmse_aulc < 0).sum() < 4):
            continue
        approved.append((arm.delta_nrmse_aulc.mean(), arm.delta_final_nrmse.mean(),
                         response["total_cost_seconds"][method], method))
    chosen = sorted(approved)[:CONFIG["stage_b"]["max_new_methods"]]
    decision = "GO" if chosen else "NO-GO"
    return decision, "all_frozen_stage_a_windows_audited", [row[-1] for row in chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("A", "B"), required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-response", type=Path,
                        help="sealed Stage A audit JSON listing methods with a complete local response audit")
    args = parser.parse_args()
    setup = CONFIG[f"stage_{args.stage.lower()}"]
    candidates = CONFIG["stage_a"]["methods"]
    methods = candidates if args.stage == "A" else setup["comparators"] + candidates
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "A":
        # Replace prior decisions before changing any of the evidence they bind.
        atomic_json(args.output / "advancement.json", {
            "frozen_config_sha256": sha256_file(STUDY / "FROZEN_CONFIG.json"),
            "status": "PENDING", "reason": "analysis_in_progress", "methods": [],
        })
    rows, status, expected_windows = [], [], {}
    if args.stage == "A":
        history = pd.read_csv(STUDY / "historical_cuda/stage_a_validation_points.csv")
        rows.extend(history.assign(stage="A", source="historical_cuda").to_dict("records"))
    for method in methods:
        for seed in SEEDS:
            data = read_window(args.run_root, args.stage, method, seed)
            directory = args.run_root / f"{method}-{seed}"
            state = "COMPLETE" if data else "INCOMPLETE" if directory.exists() else "NOT RUN"
            status.append({"method": method, "seed": seed, "status": state})
            if data:
                rows.extend(data)
                expected_windows[f"{method}-{seed}"] = window_receipts(data)
    pd.DataFrame(status).to_csv(args.output / "new_window_status.csv", index=False)
    if not rows:
        return
    raw = pd.DataFrame(rows)
    totals, paired = summarize(raw, args.stage)
    raw.to_csv(args.output / "validation_points.csv", index=False)
    totals.to_csv(args.output / "windows.csv", index=False)
    paired.to_csv(args.output / "paired_to_hybrid.csv", index=False)
    if args.stage != "A":
        return
    decision, reason, chosen = advancement_result(status, args.local_response, expected_windows, paired, candidates)
    atomic_json(args.output / "advancement.json", {
        "frozen_config_sha256": sha256_file(STUDY / "FROZEN_CONFIG.json"),
        "status": decision, "reason": reason, "methods": chosen,
        "complete_candidate_windows": len(expected_windows), "expected_candidate_windows": len(candidates) * len(SEEDS),
        "validation_points_sha256": sha256_file(args.output / "validation_points.csv"),
        "paired_results_sha256": sha256_file(args.output / "paired_to_hybrid.csv"),
        "local_response_audit_sha256": sha256_file(args.local_response) if args.local_response else None,
    })


if __name__ == "__main__":
    main()
