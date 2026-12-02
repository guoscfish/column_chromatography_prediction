"""Bind the user-authorized L1485 extension to the sealed L1005 experiment."""

from __future__ import annotations

from pathlib import Path

from src.qgeognn_al.active_learning_v2.sequential_runner import _write_json_once
from src.qgeognn_al.artifacts import sha256_file

from .handoff import read_json, read_report_seal
from .run_v3 import BATCH_SIZE, CONFIG, FINAL_ROUNDS, FIRST_BUDGET, METHODS, SEEDS, expected_fits


EXTENSION_BOUNDARY = 1005
EXTENSION_TARGET = 1485
EXTENSION_ROUND = (EXTENSION_TARGET - FIRST_BUDGET) // BATCH_SIZE
EXTENSION_COMPLETION_NAME = "phase_3_completed.json"
WHOLE_SEED_ASSIGNMENTS = {"original": list(SEEDS[:3]), "replacement": list(SEEDS[3:])}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def authorization_contents(root, source_control):
    root, source_control = root.resolve(), source_control.resolve()
    queue_path = root / "queue_contract.json"
    queue = read_json(queue_path)
    completion_path = root / "phase_2_completed.json"
    completion = read_json(completion_path)
    plan_path = source_control / "plan_1005.json"
    plan = read_json(plan_path)
    plan_sha = sha256_file(plan_path)
    report = source_control / "reports/sealed_L1005/handoff_report_receipt.json"
    report_seal = read_json(report)
    old_round = FINAL_ROUNDS[EXTENSION_BOUNDARY]
    routes = {f"{method}-{seed}" for method in METHODS for seed in SEEDS}
    fits = completion["terminal_fit_receipts_sha256"]
    config_sha = sha256_file(CONFIG)
    source_queue_sha = sha256_file(queue_path)
    source_completion_sha = sha256_file(completion_path)
    require(
        queue["frozen_config_sha256"] == plan["frozen_config_sha256"] == config_sha
        and plan["source_queue_sha256"] == source_queue_sha
        and read_json(root / "parallel/active_1005.json") == {"plan_sha256": plan_sha}
        and completion["parallel_seed_provenance"]["plan_sha256"] == plan_sha
        and plan["target"] == completion["target"] == report_seal["terminal_labels"] == EXTENSION_BOUNDARY
        and plan["boundary_labels"] == 813
        and {entry["name"]: entry["seeds"] for entry in plan["shards"]} == WHOLE_SEED_ASSIGNMENTS
        and len(plan["shards"]) == len({entry["gpu_uuid"] for entry in plan["shards"]}) == 2
        and report_seal["frozen_config_sha256"] == config_sha
        and report_seal["terminal_methods"] == list(METHODS)
        and report_seal["completion_sha256"] == source_completion_sha
        and completion["trajectories"] == len(routes) and set(fits) == routes
        and completion["test_truth_access_count"] == 0
        and all(completion[key] == value for key, value in expected_fits(old_round).items()),
        "L1485 authorization requires the complete audited L1005 experiment and its existing A100 seed assignment",
    )
    for route, expected in fits.items():
        method, seed = route.rsplit("-", 1)
        path = root / "rounds" / route / f"round_{old_round:02d}" / "fit_receipt.json"
        fit = read_json(path)
        require(sha256_file(path) == expected and
                (fit["method"], fit["seed"], fit["round"], fit["active_labels"], fit["test_truth_access_count"])
                == (method, int(seed), old_round, EXTENSION_BOUNDARY, 0),
                f"sealed L1005 fit changed: {route}")
    cumulative = expected_fits(EXTENSION_ROUND)
    return {
        "schema_version": 1,
        "authorized_by": "user",
        "authorized_at_beijing_date": "2026-12-01",
        "request": "改跑到1485吧",
        "decision": "CONTINUE_TO_L1485",
        "boundary_labels": EXTENSION_BOUNDARY,
        "target": EXTENSION_TARGET,
        "batch_size": BATCH_SIZE,
        "trajectories": len(routes),
        "methods": list(METHODS),
        "seeds": list(SEEDS),
        "additional_fits": {key: value - completion[key] for key, value in cumulative.items()},
        "cumulative_fits": cumulative,
        "frozen_config_sha256": config_sha,
        "source_queue_sha256": source_queue_sha,
        "source_control": str(source_control),
        "source_plan_sha256": plan_sha,
        "source_completion_sha256": source_completion_sha,
        "source_report_receipt_sha256": sha256_file(report),
        "shards": plan["shards"],
        "test_truth_access_count": 0,
    }


def write_extension_authorization(root: Path, source_control: Path, path: Path) -> str:
    contents = authorization_contents(root, source_control)
    read_report_seal(source_control / "reports/sealed_L1005", root / "phase_2_completed.json",
                     EXTENSION_BOUNDARY, METHODS)
    _write_json_once(path, contents)
    return sha256_file(path)


def verify_extension_authorization(root: Path, authorization: Path) -> str:
    record = read_json(authorization)
    require(record == authorization_contents(root, Path(record["source_control"])),
            "L1485 authorization differs from the user-approved scope or sealed L1005 evidence")
    return sha256_file(authorization)
