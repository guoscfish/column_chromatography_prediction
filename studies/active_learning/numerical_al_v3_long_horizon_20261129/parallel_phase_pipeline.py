"""Coordinate GPU-independent cutover and phase reports for two V3 seed shards."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .handoff import METHODS, completion_check, completion_path, prepare_reports
from .parallel_seed_control import fit_at, plan_contents, qualified_devices, route_keys
from .prepare_parallel_boundary import drain
from .run_v3 import SEEDS


MODULE = __package__
SHARDS = ("original", "replacement")


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def call(module, *args):
    subprocess.run([sys.executable, "-m", f"{MODULE}.{module}", *map(str, args)], check=True)


def verify_bridge(root, parity, completion):
    receipt = read(completion)
    _, replacement = qualified_devices(root, parity)
    history = sha256_file(root / "queue_contract.json")
    expected = {
        "status": "PASS", "target": 749, "trajectories": 30, "main_fits": 315, "auxiliary_fits": 100,
        "new_main_fits": 16, "new_auxiliary_fits": 0, "test_truth_access_count": 0,
        "source_queue_sha256": history, "parity_receipt_sha256": sha256_file(parity), "gpu_uuid": replacement,
        "plan_sha256": sha256_file(completion.with_name("bridge_plan.json")),
        "terminal_fit_receipts_sha256": {
            route: sha256_file(fit_at(root, route, 749)) for route in sorted(route_keys(SEEDS))
        },
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise RuntimeError("L749 bridge completion no longer matches the frozen queue and all 30 heads")
    attribution = receipt["second_a100_fit_attribution_sha256"]
    plan = read(completion.with_name("bridge_plan.json"))
    if (len(attribution) != 16 or set(attribution) != set(plan["missing_routes"])
            or any(sha256_file(completion.parent / "round_receipts" / route / "round_13.json") != digest
                   for route, digest in attribution.items())):
        raise RuntimeError("L749 bridge hardware attribution changed")


def pipeline(args):
    root, control, parity = args.run_root, args.control, args.parity
    if read(parity).get("status") != "PASS":
        raise RuntimeError("second A100 needs its sealed passing hardware qualification")
    control.mkdir(parents=True, exist_ok=True)
    reports = control / "reports"
    reports.mkdir(exist_ok=True)

    def status(state, **detail):
        atomic_json(control / "pipeline_status.json", {
            "state": state, "utc": datetime.now(timezone.utc).isoformat(), **detail,
        })

    def waiting(shard):
        return read(control / f"{shard}_watch.json")

    def check_watchers():
        for shard in SHARDS:
            state = waiting(shard)
            if state.get("state", "").startswith(("FAILED", "STOPPED", "BLOCKED")):
                raise RuntimeError(f"{shard} worker needs review: {state}")
        if (control / "STOP").exists():
            raise RuntimeError("dual-GPU workflow has been paused")
        return all(waiting(shard) for shard in SHARDS)

    def freeze_plan(boundary, target, review=None):
        path = control / f"plan_{target}.json"
        active = root / "parallel" / f"active_{target}.json"
        if active.is_file():
            if (read(active) != {"plan_sha256": sha256_file(path)}
                    or read(path) != plan_contents(root, parity, boundary, target, review)):
                raise RuntimeError(f"active L{target} plan differs from the verified inputs")
            return path
        options = ("--phase-one-review", review) if review is not None else ()
        call("parallel_seed_control", "plan", "--run-root", root, "--output", path, "--parity", parity,
             "--boundary", boundary, "--target", target, *options)
        return path

    def wait_for_bridge(completion):
        while True:
            check_watchers()
            bridge = read(completion.with_name("status.json"))
            if bridge.get("state", "").startswith(("FAILED", "STOPPED")):
                raise RuntimeError(f"L749 bridge requires review: {bridge}")
            status("WAITING_FOR_BRIDGE_L749", bridge=bridge)
            if completion.is_file() and bridge.get("state") == "COMPLETE":
                with completion.with_name(".bridge.lock").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        verify_bridge(root, parity, completion)
                        return
            time.sleep(args.poll_seconds)

    def finish(target, plan, review=None):
        plan_digest = sha256_file(plan)
        completion = completion_path(root, target, METHODS)
        if completion.is_file():
            completion_check(root, target, METHODS)
            provenance = read(completion).get("parallel_seed_provenance", {})
            if provenance.get("plan_sha256") != plan_digest:
                raise RuntimeError(f"sealed L{target} phase has a different hardware plan")
            return
        work = root / "parallel" / plan_digest
        while True:
            check_watchers()
            has_sealed = {shard: (work / shard / "completed.json").is_file() for shard in SHARDS}
            if all(has_sealed.values()):
                break
            status(f"RUNNING_L{target}", plan=str(plan), shard_completion=has_sealed)
            time.sleep(args.poll_seconds)
        while True:
            check_watchers()
            with (root / ".worker.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    break
            status(f"WAITING_FOR_L{target}_WORKERS_TO_EXIT")
            time.sleep(args.poll_seconds)
        options = ("--phase-one-review", review) if review is not None else ()
        call("parallel_seed_control", "aggregate", "--run-root", root, "--plan", plan, "--parity", parity, *options)

    with (control / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            deadline = time.monotonic() + 120
            while not check_watchers():
                if time.monotonic() > deadline:
                    raise RuntimeError("workers on both instances did not reach standby")
                status("WAITING_FOR_WORKERS")
                time.sleep(2)
            active_first = root / "parallel/active_813.json"
            if active_first.is_file():
                status("RESUMING_PUBLISHED_PLAN", boundary=args.boundary)
            elif args.bridge_completion is None:
                status("DRAINING_ORIGINAL_QUEUE", boundary=args.boundary)
                drain(SimpleNamespace(boundary=args.boundary, parity=parity, output=control / "original_boundary"))
            else:
                wait_for_bridge(args.bridge_completion)
            plan = freeze_plan(args.boundary, 813)
            finish(813, plan)
            status("AUDITING_L813")
            first = prepare_reports(root, reports, 813, METHODS)
            review = first / "summary/phase_1_review.json"
            full = freeze_plan(813, 1005, review)
            finish(1005, full, review)
            status("AUDITING_L1005")
            final = prepare_reports(root, reports, 1005, METHODS)
            status("COMPLETE", phase_1_report=str(first), phase_2_report=str(final))
        except Exception as error:
            status("STOPPED_REVIEW_REQUIRED", error=str(error))
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run-root", "control", "parity"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--boundary", type=int, choices=(749, 781), required=True)
    p.add_argument("--bridge-completion", type=Path)
    p.add_argument("--poll-seconds", type=int, default=30)
    args = p.parse_args()
    if args.control.resolve().is_relative_to(args.run_root.resolve()) or args.poll_seconds < 1:
        p.error("use independent pipeline control storage and a positive poll interval")
    if args.bridge_completion is not None and args.boundary != 749:
        p.error("the qualified replacement bridge seals only L749")
    pipeline(args)


if __name__ == "__main__":
    main()
