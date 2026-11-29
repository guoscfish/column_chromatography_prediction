"""Verify an exported same-card Stage A and report its advancement candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2.protocol import ids_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .plot_cuda_windows import curves
from .states import CONFIG, STUDY
from .summarize_cuda_windows import METRIC


SETUP = CONFIG["stage_a"]
CONTROLS = ("random", "hybrid", "cw_lcmd")
ENSEMBLES = {"hybrid", "qbc32", "ensemble_ivr32", "emcm_mse32"}
VALIDATION_METRICS = (METRIC, *(f"{target}_{metric}" for target in ("V1", "V2")
                               for metric in ("rmse", "mae", "r2")))


def read_json(path):
    return json.loads(path.read_text())


def verify_windows(root, contract, raw, stage="A"):
    setup = CONFIG[f"stage_{stage.lower()}"]
    source_round = setup["source_round"]
    verified = {}
    fit_counts = []
    for key in contract["worklist"]:
        method, seed_text = key.rsplit("-", 1)
        seed = int(seed_text)
        directory = root / "windows" / key
        run = read_json(directory / "run_contract.json")
        done = read_json(directory / "completed.json")
        uuid = run["gpu_uuid"].lower().removeprefix("gpu-")
        if (run["gpu"] != contract["gpu"] or uuid != contract["gpu_uuid"].lower().removeprefix("gpu-")
                or run["cuda_environment"] != contract["packages"]
                or run["source_checkpoint_sha256"] != contract["anchor_checkpoint_sha256"][seed_text]
                or run["protocol_sha256"] != contract["frozen_config_sha256"]
                or run["stage"] != stage or run["budgets"] != setup["budgets"] or run["test_label_access_count"]):
            raise RuntimeError(f"window does not match the same-device contract: {key}")
        reused = contract.get("reused_pilot_contracts", {})
        if key in reused and sha256_file(directory / "run_contract.json") != reused[key]:
            raise RuntimeError(f"reused pilot contract changed: {key}")
        points = raw[(raw.method == method) & (raw.seed == seed)].sort_values("budget")
        counts = [done[name] for name in ("main_fits", "auxiliary_new_fits", "auxiliary_reused_fits")]
        auxiliary = [4, 2] if stage == "A" else [6, 0]
        if counts != [3, *(auxiliary if method in ENSEMBLES else [0, 0])]:
            raise RuntimeError(f"unexpected main, auxiliary or reused fit count: {key}")
        fit_counts.append(counts)
        if points.budget.tolist() != setup["budgets"]:
            raise RuntimeError(f"window is missing frozen budget points: {key}")
        audit = done["label_access_audit"]
        if [item["roles"] for item in audit] != ["l0", "validation", *(["u0"] * (3 + bool(source_round)))]:
            raise RuntimeError(f"unexpected label access: {key}")
        revealed_offset = 3 if source_round else 2
        if source_round and (audit[2]["requested_rows"] != source_round * SETUP["batch_size"]
                             or not audit[2]["acquisitions_frozen"]):
            raise RuntimeError(f"historical label replay differs: {key}")
        hashes = []
        for index, point in enumerate(points.itertuples(index=False)):
            path = directory / f"round_{source_round + index:02d}/round_receipt.json"
            receipt = read_json(path)
            digest = sha256_file(path)
            if ((receipt["method"], receipt["seed"], receipt["active_labels"]) != (method, seed, point.budget)
                    or receipt["test_truth_access_count"] or digest != point.round_receipt_sha256
                    or not receipt["validation"]["all_outputs_finite"] or not point.all_outputs_finite
                    or not np.allclose([receipt["validation"][name] for name in VALIDATION_METRICS],
                                       [getattr(point, name) for name in VALIDATION_METRICS], atol=1e-12, rtol=0)):
                raise RuntimeError(f"validation point differs from its receipt: {key} L{point.budget}")
            ids = receipt["outgoing_ids"]
            if index < len(setup["budgets"]) - 1:
                revealed = audit[index + revealed_offset]
                if (len(ids) != SETUP["batch_size"] or len(set(ids)) != len(ids)
                        or revealed["requested_rows"] != len(ids) or not revealed["acquisitions_frozen"]
                        or revealed["requested_ids_hash"] != ids_hash(ids)):
                    raise RuntimeError(f"reveal does not match its sealed batch: {key} L{point.budget}")
            elif ids:
                raise RuntimeError(f"terminal budget has an outgoing batch: {key}")
            hashes.append(digest)
        verified[key] = hashes
    expected_counts = [120, 80, 40] if stage == "A" else [45, 30, 0]
    if np.sum(fit_counts, axis=0).tolist() != expected_counts:
        raise RuntimeError("main, auxiliary or reused fit counts differ from the frozen block")
    if (raw[raw.budget == setup["budgets"][0]].groupby("seed")[METRIC].agg(np.ptp) > 1e-12).any():
        raise RuntimeError("methods do not share the same frozen anchor validation within each seed")
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    root = args.summary
    contract = read_json(root / "queue_contract.json")
    status = read_json(root / "status.json")
    methods = (*SETUP["methods"], *CONTROLS)
    expected = {f"{method}-{seed}" for method in methods for seed in SETUP["seeds"]}
    if (status["status"] != "COMPLETE" or status["completed"] != contract["worklist"]
            or len(status["completed"]) != len(expected) or set(status["completed"]) != expected
            or contract["frozen_config_sha256"] != sha256_file(STUDY / "FROZEN_CONFIG.json")
            or contract["test_truth_access_count"]
            or any((root / path).read_text().strip() != "0" for path in ("training_exit_code", "exit_code"))):
        raise RuntimeError("wait for every A100 window and the local-response audit")
    raw = pd.read_csv(root / "validation_points.csv")
    paired = pd.read_csv(root / "paired_metrics.csv")
    if len(raw) != 160 or len(paired) != 40:
        raise RuntimeError("expected 160 budget points and 40 paired windows")
    verified = verify_windows(root, contract, raw)
    local = root / "local_response"
    audit = read_json(local / "local_response_audit.json")
    costs = audit["total_cost_seconds"]
    if (audit["stage"] != "A" or audit["frozen_config_sha256"] != contract["frozen_config_sha256"]
            or audit["test_truth_access_count"] or audit["verified_window_round_receipts"] != verified
            or set(audit["methods_with_complete_audit"]) != set(methods) or set(costs) != set(methods)
            or any(not np.isfinite(cost) or cost <= 0 for cost in costs.values())):
        raise RuntimeError("local-response audit does not match the 40-window A100 block")
    for name, field in (
        ("validation_local_response.csv", "response_sha256"), ("outgoing_batch_geometry.csv", "geometry_sha256"),
        ("window_round_mechanisms.csv", "window_round_mechanisms_sha256"),
    ):
        if sha256_file(local / name) != audit[field]:
            raise RuntimeError(f"local-response artifact differs: {name}")
    for name, keys, length in (
        ("validation_local_response.csv", ["method", "seed", "budget", "axis", "endpoint"], 1600),
        ("outgoing_batch_geometry.csv", ["method", "seed", "budget_before", "axis"], 600),
    ):
        table = pd.read_csv(local / name)
        if len(table) != length or table.duplicated(keys).any():
            raise RuntimeError(f"incomplete or duplicate local-response observations: {name}")
    mechanisms = pd.read_csv(local / "window_round_mechanisms.csv")
    measured = mechanisms.main_fit_seconds.fillna(0) + mechanisms.acquisition_and_auxiliary_seconds.fillna(0)
    measured_total = measured.groupby(mechanisms.method).sum().sort_index()
    if (len(mechanisms) != len(raw) or mechanisms.duplicated(["method", "seed", "budget"]).any()
            or not np.allclose(measured_total, pd.Series(costs).sort_index(), rtol=0, atol=1e-6)):
        raise RuntimeError("mechanism timings do not match the audited fit and acquisition costs")
    points = raw.pivot(index=["method", "seed"], columns="budget", values=METRIC).sort_index()
    end = SETUP["budgets"][-1]
    aulc = np.trapezoid(points.to_numpy(), points.columns.to_numpy(), axis=1) / (end - SETUP["budgets"][0])
    stats = pd.DataFrame({"nrmse_aulc": aulc, "final_nrmse": points[end]}, index=points.index)
    for field in ("nrmse_aulc", "final_nrmse"):
        stats[f"delta_{field}"] = stats[field] - stats[field].xs("hybrid", level="method")
    threshold = stats.loc["random", "final_nrmse"].mean()
    reference = paired.set_index(["method", "seed"]).sort_index()
    if (not reference.index.equals(stats.index)
            or not np.allclose(reference[stats.columns], stats, rtol=0, atol=1e-12)
            or not np.allclose(reference["common_threshold_nrmse"], threshold, rtol=0, atol=1e-12)):
        raise RuntimeError("paired metrics do not reproduce from the sealed validation rows")
    summary = stats.groupby(level="method").mean()
    summary["aulc_improving_seeds"] = stats.delta_nrmse_aulc.lt(0).groupby(level="method").sum()
    summary["endpoint_improving_seeds"] = stats.delta_final_nrmse.lt(0).groupby(level="method").sum()
    crosses = points.le(threshold)
    reached = crosses.any(axis=1)
    first = crosses.idxmax(axis=1).where(reached)
    if (not np.allclose(reference["first_label_count_at_threshold"], first, equal_nan=True)
            or reference["threshold_crossing_status"].tolist() != np.where(reached, "observed", "right_censored").tolist()):
        raise RuntimeError("A100 Random threshold crossing does not reproduce from validation rows")
    summary["random_threshold_crossing_seeds"] = reached.groupby(level="method").sum()
    summary["cost_seconds"] = pd.Series(costs)
    summary = summary.sort_values(["delta_nrmse_aulc", "delta_final_nrmse", "cost_seconds"])
    qualified = summary[(summary.delta_nrmse_aulc <= 0) & (summary.delta_final_nrmse <= 0)
                        & (summary.aulc_improving_seeds >= 4)]
    candidates = qualified.index.intersection(SETUP["methods"], sort=False).tolist()[:CONFIG["stage_b"]["max_new_methods"]]
    summary.to_csv(root / "method_summary.csv")
    curves(raw, paired, "A", root / "validation_and_paired_aulc.png")
    atomic_json(root / "a100_screening_decision.json", {
        "result": "CANDIDATES_FOR_STAGE_B" if candidates else "NO_GO",
        "methods": candidates, "stage_b_executed": False, "stage_c_executed": False,
        "completed_windows": len(verified), "gpu_uuid": contract["gpu_uuid"], "test_truth_access_count": 0,
        "queue_contract_sha256": sha256_file(root / "queue_contract.json"),
        "paired_metrics_sha256": sha256_file(root / "paired_metrics.csv"),
        "local_response_audit_sha256": sha256_file(local / "local_response_audit.json"),
    })


if __name__ == "__main__":
    main()
