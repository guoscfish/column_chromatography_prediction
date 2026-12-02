"""Move the three unfinished seeds to three qualified A100s at a sealed round."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import time
from uuid import uuid4

from src.qgeognn_al.active_learning_v2.sequential_runner import _write_json_once
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .extension_contract import EXTENSION_COMPLETION_NAME, EXTENSION_ROUND, EXTENSION_TARGET, verify_extension_authorization
from .extension_pipeline import call, read, verify_completion, verify_report
from .handoff import try_lock
from .repartition_control import verify_third_device
from .run_v3 import BATCH_SIZE, FIRST_BUDGET, METHODS, SEEDS, now


NEW_SHARDS = ("original_157", "replacement_887", "third_2357")


def pending_cut(root, parent_work):
    """Identify the last active trajectory before the original A100 can drain."""
    original = read(parent_work / "original/status.json")
    active = original.get("active") or {}
    current_generation = active.get("source_round", 0)
    if not (original.get("status") == "RUNNING" and active.get("trajectory") == f"{METHODS[-1]}-{SEEDS[2]}"
            and 21 <= current_generation < EXTENSION_ROUND - 1):
        return None
    destination = current_generation + 1
    for method in METHODS:
        for seed in SEEDS[:3]:
            route = root / "rounds" / f"{method}-{seed}"
            current_fit = route / f"round_{destination:02d}" / "fit_receipt.json"
            should_be_sealed = route.name != active["trajectory"]
            if current_fit.is_file() != should_be_sealed:
                return None
    return FIRST_BUDGET + BATCH_SIZE * destination


def ready(watcher, checked_at):
    if watcher.get("state") != "WAITING_FOR_PLAN" or watcher.get("target") != EXTENSION_TARGET:
        return False
    # Heartbeats are visible across hosts even when advisory lock scopes differ.
    seen = datetime.fromisoformat(watcher["utc"])
    return -10 <= (checked_at - seen).total_seconds() <= 45


def drain_original(root, source_control, parent_work, new_control, status, delay, check, all_ready):
    flag = source_control / "STOP_REQUESTED"
    while not flag.is_file():
        check()
        if (source_control / "STOP").is_file():
            raise RuntimeError("the existing L1485 run was independently paused")
        old_status = read(source_control / "pipeline_status.json").get("state", "")
        if old_status.startswith(("FAILED", "STOPPED")):
            raise RuntimeError(f"the existing L1485 run needs review: {old_status}")
        replacement_done = (parent_work / "replacement/completed.json").is_file()
        boundary = pending_cut(root, parent_work) if replacement_done else None
        if boundary is not None and all_ready():
            _write_json_once(flag, {"purpose": "move each unfinished seed at a sealed checkpoint",
                                    "boundary_labels": boundary, "continuation_control": str(new_control)})
            break
        status("WAITING_FOR_REPARTITION_BOUNDARY", replacement_sealed=replacement_done,
               original_active=read(parent_work / "original/status.json").get("active"))
        time.sleep(delay)

    request = read(flag)
    if request.get("continuation_control") != str(new_control):
        raise RuntimeError("the previous stop request belongs to a different operation")
    boundary = request["boundary_labels"]
    while True:
        check()
        status("SEALING_REPARTITION_BOUNDARY", boundary_labels=boundary)
        with try_lock(source_control / "pipeline.lock") as pipeline_idle:
            with try_lock(source_control / ".original_watch.lock") as watcher_idle:
                with try_lock(root / ".worker.lock") as output_idle:
                    if pipeline_idle and watcher_idle and output_idle:
                        return boundary
        time.sleep(delay)


def pipeline(args):
    root, source, control = args.run_root, args.source_control, args.control
    control.mkdir(parents=True, exist_ok=True)
    parent = source / "plan_1485.json"
    parent_sha = sha256_file(parent)
    parent_work = root / "parallel" / parent_sha
    authorization = source / "extension_authorization.json"
    plan = control / "plan_repartition.json"
    active = root / "parallel/repartition/active_1485.json"
    completion = root / EXTENSION_COMPLETION_NAME

    def status(state, **details):
        atomic_json(control / "pipeline_status.json", {"state": state, "utc": now(), **details})

    def check():
        if any((control / name).is_file() for name in ("STOP", "STOP_REQUESTED")):
            raise RuntimeError("the repartitioned L1485 run was paused")
        workers = {name: read(control / f"{name}_watch.json") for name in NEW_SHARDS}
        for name, watcher in workers.items():
            if watcher.get("state", "").startswith(("FAILED", "STOPPED", "BLOCKED")):
                raise RuntimeError(f"L1485 {name} watcher stopped: {watcher}")
        return workers

    def all_ready():
        workers = check()
        checked_at = datetime.now(timezone.utc)
        return all(ready(watcher, checked_at) for watcher in workers.values())

    validation_args = ("--run-root", root, "--parent-plan", parent, "--parity", args.parity,
                       "--third-parity", args.third_parity, "--extension-authorization", authorization)
    with (control / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            auth_sha = verify_extension_authorization(root, authorization)
            verify_third_device(root, args.third_parity)
            if not active.is_file():
                while not all_ready():
                    status("WAITING_FOR_REPARTITION_WORKERS")
                    time.sleep(args.poll_seconds)
                boundary = drain_original(root, source, parent_work, control, status, args.poll_seconds, check,
                                          all_ready)
                status("PUBLISHING_REPARTITION_PLAN", boundary_labels=boundary)
                call("repartition_control", "plan", *validation_args, "--boundary", boundary, "--output", plan)
            plan_sha = sha256_file(plan)
            work = root / "parallel" / "repartition" / plan_sha
            while not completion.is_file():
                check()
                sealed = {name: (work / name / "completed.json").is_file() for name in NEW_SHARDS}
                status("RUNNING_L1485_REPARTITION", plan=str(plan), shard_completion=sealed)
                if all(sealed.values()):
                    with try_lock(root / ".worker.lock") as idle:
                        if idle:
                            break
                time.sleep(args.poll_seconds)
            if not completion.is_file():
                status("VERIFYING_L1485_TRAJECTORIES", plan=str(plan))
                call("repartition_control", "aggregate", *validation_args, "--plan", plan)
            verify_completion(completion, parent_sha, auth_sha)

            reports = source / "reports"
            destination = reports / "sealed_L1485"
            if not destination.is_dir():
                status("AUDITING_L1485", completion_sha256=sha256_file(completion))
                report = reports / f".L1485-repartition-report-{uuid4().hex}"
                call("report_extension", "--run-root", root, "--output", report,
                     "--extension-authorization", authorization)
                verify_report(report, completion, auth_sha)
                report.rename(destination)
            else:
                verify_report(destination, completion, auth_sha)
            status("COMPLETE", report=str(destination), completion_sha256=sha256_file(completion))
        except Exception as error:
            status("STOPPED_REVIEW_REQUIRED", error=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "source-control", "control", "parity", "third-parity"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--poll-seconds", type=int, default=5)
    args = parser.parse_args()
    if (args.poll_seconds < 1 or args.control.is_relative_to(args.run_root)
            or args.run_root.is_relative_to(args.control) or args.control.is_relative_to(args.source_control)
            or args.source_control.is_relative_to(args.control)):
        parser.error("use an independent control directory and positive polling interval")
    pipeline(args)


if __name__ == "__main__":
    main()
