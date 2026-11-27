"""Run the frozen Stage A worklist serially on one qualified physical GPU."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .run_cuda import fit_recovery_status, interrupted_fit_directories, physical_gpu_uuid
from .states import CONFIG, STUDY


def utc():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--shards", type=int, choices=(1, 2), default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--vjp-proof", type=Path)
    parser.add_argument("--continue-verified-hardware", action="store_true")
    for name in ("anchor-root", "lease-root", "output", "hardware-parity", "vjp-receipt"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shards:
        parser.error("shard index must be in the configured range")
    gpu_uuid = physical_gpu_uuid(args.gpu)
    parity = json.loads(args.hardware_parity.read_text())
    smoke = json.loads(args.vjp_receipt.read_text())
    seeds = CONFIG["stage_a"]["seeds"]
    if (parity["status"] != "PASS" or set(parity["passed_seeds"]) != set(seeds)
            or parity["test_truth_access_count"] != 0
            or smoke.get("gpu_uuid", "").lower().removeprefix("gpu-") != gpu_uuid.lower().removeprefix("gpu-")
            or not smoke["results"]["row_repeat_bitwise"]
            or smoke["test_truth_access_count"] != 0):
        raise RuntimeError("all five hardware-parity seeds and the GPU row oracle are required")

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".queue-layout.lock").open("a") as layout_lock:
        fcntl.flock(layout_lock, fcntl.LOCK_EX)
        layout_path = args.output / "queue_layout.json"
        layout = {"shards": args.shards, "frozen_config_sha256": sha256_file(STUDY / "FROZEN_CONFIG.json")}
        if layout_path.exists() and json.loads(layout_path.read_text()) != layout:
            raise RuntimeError("queue layout changed after dispatch")
        atomic_json(layout_path, layout)
    with (args.output / f".queue-{args.shard_index}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        windows = args.output / "windows"
        logs = args.output / "logs"
        windows.mkdir(exist_ok=True)
        logs.mkdir(exist_ok=True)
        queue_id = uuid4().hex[:12]
        config_digest = sha256_file(STUDY / "FROZEN_CONFIG.json")
        run_receipt = {
            "queue_id": queue_id, "host": os.uname().nodename,
            "pid": os.getpid(), "gpu": args.gpu, "started": utc(), "frozen_config_sha256": config_digest,
            "shards": args.shards, "shard_index": args.shard_index, "physical_gpu_uuid": gpu_uuid,
            "hardware_parity_sha256": sha256_file(args.hardware_parity),
            "vjp_receipt_sha256": sha256_file(args.vjp_receipt),
            "vjp_proof_sha256": sha256_file(args.vjp_proof) if args.vjp_proof else None,
        }
        state_file = args.output / f"status-{args.shard_index}.json"
        completed = []
        gradient_methods = {"gradient_ivr32", "emcm_mse32"}
        plans = [
            (method, seed)
            for method in CONFIG["stage_a"]["methods"]
            for index, seed in enumerate(seeds)
            if (index + int(method not in gradient_methods)) % args.shards == args.shard_index
        ]
        for method, seed in plans:
            key = f"{method}-{seed}"
            window = windows / key
            if (window / "completed.json").exists():
                completed.append(key)
                continue
            interrupted = [directory for directory in window.glob("round_*")
                           if not (directory / "round_receipt.json").exists()]
            if any(fit_recovery_status(fit) == "partial" for directory in interrupted
                   for fit in interrupted_fit_directories(directory)):
                # An interrupted optimizer state is unavailable. Never
                # silently spend a second fit for the same attempt.
                atomic_json(state_file, {**run_receipt, "status": "RECONCILE_INCOMPLETE_WINDOW",
                                         "current": key, "completed": completed, "updated": utc()})
                return 1
            log = logs / f"{key}-{queue_id}.log"
            atomic_json(state_file, {**run_receipt, "status": "RUNNING", "current": key, "log": str(log),
                                     "completed": completed, "updated": utc()})
            command = [
                sys.executable, "-m", "studies.active_learning.numerical_al_v2_20261127.run_cuda",
                "--stage", "A", "--method", method, "--seed", str(seed), "--gpu", str(args.gpu),
                "--anchor-root", str(args.anchor_root), "--lease-root", str(args.lease_root),
                "--output", str(window), "--anchor-cache", str(args.output / "shared_l333_gradients"),
            ]
            if args.continue_verified_hardware:
                command += ["--continue-verified-hardware", str(args.hardware_parity)]
            if args.vjp_proof is not None and method in gradient_methods:
                command += ["--vjp-proof", str(args.vjp_proof)]
            with log.open("x") as output:
                worker = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                                        env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu_uuid})
            if worker.returncode or not (window / "completed.json").exists():
                atomic_json(state_file, {**run_receipt, "status": "FAILED", "current": key, "log": str(log),
                                         "returncode": worker.returncode, "completed": completed, "updated": utc()})
                return 1
            completed.append(key)
        atomic_json(state_file, {**run_receipt, "status": "COMPLETE", "completed": completed,
                                 "updated": utc(), "main_fit_count": 3 * len(completed)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
