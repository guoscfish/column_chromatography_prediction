"""Supervise admitted V3 work in bounded GPU chunks, pausing for a busy shared slot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json


STUDY = Path(__file__).resolve().parent
CONFIG_PATH = STUDY / "FROZEN_CONFIG.json"
CONFIG = json.loads(CONFIG_PATH.read_text())
MODULE = "studies.active_learning.numerical_al_v3_long_horizon_20261129.run_v3"


def verify_admission(path):
    receipt = json.loads(path.read_text())
    entries = receipt.get("rows")
    if receipt.get("mode") != "live" or not isinstance(entries, list):
        raise RuntimeError("missing admission trajectory list")
    wanted = {(seed, method["id"]) for seed in CONFIG["seeds"] for method in CONFIG["methods"]}
    observed = {(row["seed"], row["method"]) for row in entries if row["status"] == "ADMITTED"}
    if observed != wanted or len(entries) != len(wanted):
        raise RuntimeError("complete physical archive admission is required before dispatch")


def supervise(args):
    verify_admission(args.admission)
    args.control.mkdir(parents=True, exist_ok=True)
    admission_hash = sha256_file(args.admission)
    with (args.control / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        common = [
            sys.executable, "-m", MODULE, "--gpu", str(args.gpu), "--anchor-root", str(args.anchor_root),
            "--stage-a", str(args.stage_a), "--lease-root", str(args.lease_root), "--output", str(args.output),
            "--target", str(args.target),
        ]
        if args.target == 1005:
            common.extend(("--phase-one-review", str(args.phase_one_review)))
            if args.priority_four:
                common.append("--priority-four")

        def write(state, **detail):
            atomic_json(args.control / "supervisor.json", {
                "state": state, "target": args.target, "pid": os.getpid(),
                "observed_utc": datetime.now(timezone.utc).isoformat(),
                "admission_sha256": admission_hash, **detail,
            })

        complete = ("phase_1_completed.json" if args.target == 813 else
                    "phase_2_priority_four_completed.json" if args.priority_four else "phase_2_completed.json")
        smoke = args.control / "cuda_smoke.json"
        worker_status = args.output / "status.json"
        smoke_fit = args.output / "rounds/fixed_chemical32-157/round_01/fit_receipt.json"
        first_dispatch = args.target == 813 and not smoke.is_file()

        def seal_smoke(status):
            counts = (status["main_fits"], status["auxiliary_fits"])
            if (counts != (1, 0) or status["test_truth_access_count"] != 0
                    or status["progress"]["fixed_chemical32-157"]["active_labels"] != 365):
                write("FAILED_CUDA_SMOKE", main_fits=counts[0])
                raise RuntimeError("first same-card round did not seal the registered smoke")
            atomic_json(smoke, {
                "result": "PASS", "new_main_fits": counts[0], "new_auxiliary_fits": counts[1],
                "fit_receipt_sha256": sha256_file(smoke_fit), "test_truth_access_count": 0,
            })

        if first_dispatch and smoke_fit.is_file() and worker_status.is_file():
            status = json.loads(worker_status.read_text())
            if status["status"] == "PAUSED":
                seal_smoke(status)
                first_dispatch = False
        previous = None
        while not (args.output / complete).is_file():
            if args.wait_seconds and not first_dispatch:
                time.sleep(args.wait_seconds)
            chunk = 1 if first_dispatch else args.chunk_size
            write("REQUESTING_GPU", chunk_main_fits=chunk)
            result = subprocess.run([*common, "--stop-after-main-fits", str(chunk)], check=False)
            if result.returncode == 75:
                write("WAITING_FOR_EXCLUSIVE_GPU", retry_seconds=args.poll_seconds)
                time.sleep(args.poll_seconds)
                continue
            if result.returncode != 0:
                write("FAILED_WORKER", exit_code=result.returncode)
                raise RuntimeError(f"V3 runner exited {result.returncode}")
            status = json.loads(worker_status.read_text())
            counts = (status["main_fits"], status["auxiliary_fits"])
            if status["failures"] or counts == previous:
                write("FAILED_ROUND_OR_PROGRESS", worker_status=status["status"], main_fits=counts[0])
                raise RuntimeError("a trajectory needs engineering review")
            previous = counts
            if first_dispatch:
                seal_smoke(status)
                first_dispatch = False
            write("CHUNK_SEALED", main_fits=counts[0], auxiliary_fits=counts[1])
        write("COMPLETE", completion_receipt_sha256=sha256_file(args.output / complete))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("admission", "control", "anchor-root", "stage-a", "lease-root", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--target", type=int, choices=(813, 1005), default=813)
    parser.add_argument("--phase-one-review", type=Path)
    parser.add_argument("--priority-four", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--wait-seconds", type=int, default=8)
    args = parser.parse_args()
    if (args.chunk_size < 1 or args.poll_seconds < 1 or args.wait_seconds < 0
            or (args.target == 1005) != bool(args.phase_one_review)
            or (args.priority_four and args.target != 1005)
            or args.control.resolve() == args.output.resolve()
            or args.control.resolve().is_relative_to(args.output.resolve())):
        parser.error("invalid V3 phase, control directory, or GPU resource bounds")
    supervise(args)


if __name__ == "__main__":
    main()
