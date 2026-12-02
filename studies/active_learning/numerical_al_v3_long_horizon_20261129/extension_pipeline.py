"""Hand off the sealed L1005 run to the newly authorized L1485 A100 shards."""

from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .extension_contract import (EXTENSION_BOUNDARY, EXTENSION_COMPLETION_NAME, EXTENSION_ROUND, EXTENSION_TARGET,
                                 verify_extension_authorization, write_extension_authorization)
from .handoff import read_json, try_lock
from .run_v3 import METHODS, SEEDS, expected_fits, now


SHARDS = ("original", "replacement")


def read(path):
    return read_json(path) if path.is_file() else {}


def call(module, *values):
    subprocess.run([sys.executable, "-m", f"{__package__}.{module}", *map(str, values)], check=True)


def wait_source(source, running, status, delay):
    while True:
        running()
        prior = read(source / "pipeline_status.json")
        if prior.get("state") == "COMPLETE":
            with try_lock(source / "pipeline.lock") as idle:
                if idle:
                    return
        if prior.get("state", "").startswith(("FAILED", "STOPPED", "BLOCKED")):
            raise RuntimeError(f"L1005 report pipeline stopped: {prior}")
        status("WAITING_FOR_L1005_REPORT", prior_state=prior.get("state"))
        time.sleep(delay)


def verify_completion(path, plan_sha, authorization_sha):
    receipt = read(path)
    expected = {**expected_fits(EXTENSION_ROUND), "target": EXTENSION_TARGET,
                "trajectories": len(METHODS) * len(SEEDS), "test_truth_access_count": 0}
    if (any(receipt.get(key) != value for key, value in expected.items())
            or receipt.get("parallel_seed_provenance", {}).get("plan_sha256") != plan_sha
            or receipt.get("extension_authorization_sha256") != authorization_sha):
        raise RuntimeError("L1485 terminal receipt differs from the authorized work and active plan")


def verify_report(directory, completion, authorization_sha):
    receipt = read(directory / "report_receipt.json")
    expected = {**expected_fits(EXTENSION_ROUND), "status": "PASS", "target": EXTENSION_TARGET,
                "trajectories": len(METHODS) * len(SEEDS), "test_truth_access_count": 0,
                "completion_sha256": sha256_file(completion), "extension_authorization_sha256": authorization_sha}
    if any(receipt.get(key) != value for key, value in expected.items()) or not receipt.get("artifacts_sha256"):
        raise RuntimeError("L1485 report is not bound to the verified completion and authorization")
    for name, digest in receipt["artifacts_sha256"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or sha256_file(path) != digest:
            raise RuntimeError(f"L1485 report artifact changed: {name}")


def pipeline(args):
    root, source, control, parity = args.run_root, args.source_control, args.control, args.parity
    control.mkdir(parents=True, exist_ok=True)
    reports = control / "reports"
    reports.mkdir(exist_ok=True)
    authorization = control / "extension_authorization.json"
    plan = control / "plan_1485.json"
    active = root / "parallel/active_1485.json"
    completion = root / EXTENSION_COMPLETION_NAME

    def status(state, **details):
        atomic_json(control / "pipeline_status.json", {"state": state, "utc": now(), **details})

    def running():
        if any((control / name).is_file() for name in ("STOP", "STOP_REQUESTED")):
            raise RuntimeError("L1485 continuation was paused")

    def worker_states():
        running()
        states = {name: read(control / f"{name}_watch.json") for name in SHARDS}
        for name, worker in states.items():
            if worker.get("state", "").startswith(("FAILED", "STOPPED", "BLOCKED")):
                raise RuntimeError(f"L1485 {name} watcher stopped: {worker}")
        return states

    def watchers_ready(workers):
        for name, worker in workers.items():
            if worker.get("target") != EXTENSION_TARGET or worker.get("state") != "WAITING_FOR_PLAN":
                return False
            with try_lock(control / f".{name}_watch.lock") as idle:
                if idle:
                    return False
        return True

    with (control / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if authorization.is_file():
                auth_sha = verify_extension_authorization(root, authorization)
            else:
                wait_source(source, running, status, args.poll_seconds)
                auth_sha = write_extension_authorization(root, source, authorization)

            if not active.is_file():
                while True:
                    workers = worker_states()
                    if watchers_ready(workers):
                        break
                    status("WAITING_FOR_L1485_WORKERS", workers=workers)
                    time.sleep(args.poll_seconds)
                status("PUBLISHING_L1485_PLAN", authorization_sha256=auth_sha)
                call("parallel_seed_control", "plan", "--run-root", root, "--output", plan, "--parity", parity,
                     "--boundary", EXTENSION_BOUNDARY, "--target", EXTENSION_TARGET,
                     "--extension-authorization", authorization)

            plan_sha = sha256_file(plan)
            if (read(active) != {"plan_sha256": plan_sha}
                    or read(plan).get("extension_authorization_sha256") != auth_sha):
                raise RuntimeError("active L1485 plan does not match the user-authorized extension")

            work = root / "parallel" / plan_sha
            while not completion.is_file():
                worker_states()
                sealed = {name: (work / name / "completed.json").is_file() for name in SHARDS}
                if all(sealed.values()):
                    with try_lock(root / ".worker.lock") as idle:
                        if idle:
                            break
                    status("WAITING_FOR_L1485_WORKERS_TO_EXIT")
                else:
                    status("RUNNING_L1485", plan=str(plan), shard_completion=sealed)
                time.sleep(args.poll_seconds)
            if not completion.is_file():
                status("VERIFYING_L1485_TRAJECTORIES", plan=str(plan))
                call("parallel_seed_control", "aggregate", "--run-root", root, "--plan", plan, "--parity", parity,
                     "--extension-authorization", authorization)
            verify_completion(completion, plan_sha, auth_sha)

            destination = reports / "sealed_L1485"
            if not destination.is_dir():
                status("AUDITING_L1485", completion_sha256=sha256_file(completion))
                pending = reports / f".L1485-report-{uuid4().hex}"
                call("report_extension", "--run-root", root, "--output", pending,
                     "--extension-authorization", authorization)
                verify_report(pending, completion, auth_sha)
                pending.rename(destination)
            else:
                verify_report(destination, completion, auth_sha)
            status("COMPLETE", report=str(destination), completion_sha256=sha256_file(completion))
        except Exception as error:
            status("STOPPED_REVIEW_REQUIRED", error=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "source-control", "control", "parity"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--poll-seconds", type=int, default=15)
    args = parser.parse_args()
    if (args.poll_seconds < 1 or args.run_root.is_relative_to(args.control)
            or args.control.is_relative_to(args.run_root) or args.control.is_relative_to(args.source_control)
            or args.source_control.is_relative_to(args.control)):
        parser.error("use an independent control directory and positive polling interval")
    pipeline(args)


if __name__ == "__main__":
    main()
