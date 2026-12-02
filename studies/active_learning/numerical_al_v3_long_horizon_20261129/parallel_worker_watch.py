"""Watch the shared V3 pipeline plans and run one GPU's registered seed shard."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
import time

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .extension_contract import EXTENSION_COMPLETION_NAME, EXTENSION_ROUND, EXTENSION_TARGET
from .handoff import completion_check, completion_path
from .parallel_seed_worker import (
    BUSY, ROUTES, WAITING_FOR_PEER, Busy, cuda, exclusive, qualified, require, same_uuid, verify_boundary,
)
from .run_v3 import CONFIG, METHODS, expected_fits, now


MODULE = f"{__package__}.parallel_seed_worker"
STOP_FILES = ("STOP", "STOP_REQUESTED")


class PipelineStopped(RuntimeError):
    pass


def check_stop(control):
    for name in STOP_FILES:
        if (control / name).exists():
            raise PipelineStopped(f"cooperative stop requested via {name}")
    path = control / "pipeline_status.json"
    if path.is_file():
        status = seq._json(path)
        state = status.get("state", status.get("status", ""))
        if isinstance(state, str) and state.startswith(("FAILED", "STOPPED", "BLOCKED")):
            raise PipelineStopped(f"pipeline status is {state}")


def phase_already_complete(root, target):
    if target == EXTENSION_TARGET:
        path = root / EXTENSION_COMPLETION_NAME
        if not path.is_file():
            return False
        receipt = seq._json(path)
        terminals = receipt["terminal_fit_receipts_sha256"]
        require(receipt["target"] == target and receipt["trajectories"] == len(ROUTES)
                and set(terminals) == ROUTES and receipt["test_truth_access_count"] == 0
                and all(receipt[key] == value for key, value in expected_fits(EXTENSION_ROUND).items()),
                "L1485 completion does not match the authorized cohort")
        verify_boundary(root, {"boundary_labels": target, "boundary_fit_receipts_sha256": terminals})
        return True
    path = completion_path(root, target, METHODS)
    if not path.is_file():
        return False
    completion_check(root, target, METHODS)
    return True


def wait_plan(args, target, uuid, status):
    path = args.control / f"plan_{target}.json"
    active = args.run_root / "parallel" / f"active_{target}.json"
    while True:
        check_stop(args.control)
        if phase_already_complete(args.run_root, target):
            status("PHASE_ALREADY_SEALED", target=target)
            return None
        if path.is_file() and (target != EXTENSION_TARGET or active.is_file()):
            plan = seq._json(path)
            planned_shard = next((shard for shard in plan["shards"] if shard["name"] == args.shard), None)
            require(plan["target"] == target and planned_shard is not None
                    and same_uuid(planned_shard["gpu_uuid"], uuid), "published plan does not bind this watcher")
            digest = sha256_file(path)
            if target == EXTENSION_TARGET:
                require(seq._json(active) == {"plan_sha256": digest}, "published L1485 pin differs from its plan")
            return path, digest, planned_shard
        status("WAITING_FOR_PLAN", target=target)
        time.sleep(args.poll_seconds)


def check_shard_completion(path, target, plan_sha, shard):
    if not path.is_file():
        return False
    value = seq._json(path)
    require(
        value["target"] == target
        and value["plan_sha256"] == plan_sha
        and value["shard"] == shard["name"]
        and same_uuid(value["gpu_uuid"], shard["gpu_uuid"])
        and value["seeds"] == shard["seeds"]
        and value["trajectories"] == len(shard["seeds"]) * len(METHODS)
        and value["test_truth_access_count"] == 0,
        "shard completion does not match the published plan",
    )
    return True


def dispatch(args, target, path, plan_sha, shard, status):
    shard_root = args.run_root / "parallel" / plan_sha / args.shard
    completion = shard_root / "completed.json"
    review = args.phase_one_review or args.control / "reports/sealed_L813/summary/phase_1_review.json"
    authorization = args.extension_authorization if target == EXTENSION_TARGET else None
    command = [
        sys.executable, "-m", MODULE, "--plan", str(path), "--parity", str(args.parity),
        "--shard", args.shard, "--gpu", str(args.gpu), "--anchor-root", str(args.anchor_root),
        "--stage-a", str(args.stage_a), "--lease-root", str(args.lease_root), "--output", str(args.run_root),
        "--stop-after-main-fits", str(args.chunk_size),
    ]
    if target == 1005:
        command.extend(("--phase-one-review", str(review)))
    if target == EXTENSION_TARGET:
        require(authorization is not None, "L1485 watcher requires its extension authorization path")
        command.extend(("--extension-authorization", str(authorization)))
        for name in STOP_FILES:
            command.extend(("--stop-file", str(args.control / name)))
    if args.limit_peer_lead:
        command.append("--limit-peer-lead")
    while not check_shard_completion(completion, target, plan_sha, shard):
        check_stop(args.control)
        require(sha256_file(path) == plan_sha, "published Phase plan changed while the worker was waiting")
        if (not args.parity.is_file() or (target == 1005 and not review.is_file())
                or (authorization is not None and not authorization.is_file())):
            status("WAITING_FOR_PLAN_EVIDENCE", target=target, plan_sha256=plan_sha)
            time.sleep(args.poll_seconds)
            continue
        status("RUNNING_SHARD_CHUNK", target=target, plan_sha256=plan_sha, max_fits=args.chunk_size)
        with (args.control / f"{args.shard}_L{target}.log").open("a") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        if result.returncode in (BUSY, WAITING_FOR_PEER):
            status("WAITING_FOR_GPU" if result.returncode == BUSY else "WAITING_FOR_PEER",
                   target=target, plan_sha256=plan_sha)
            time.sleep(args.poll_seconds)
        elif result.returncode:
            raise RuntimeError(f"L{target} {args.shard} worker exited {result.returncode}")
        elif not check_shard_completion(completion, target, plan_sha, shard):
            snapshot = seq._json(shard_root / "status.json")
            require(snapshot["plan_sha256"] == plan_sha
                    and snapshot["status"] in ("PAUSED", "WAITING_FOR_PEER"),
                    "worker returned without a sealed chunk or pending peer state")
            status("CHUNK_SEALED", target=target, plan_sha256=plan_sha,
                   new_main_fits=snapshot["new_main_fits"], new_auxiliary_fits=snapshot["new_auxiliary_fits"])
            if args.wait_seconds:
                time.sleep(args.wait_seconds)
    status("SHARD_SEALED", target=target, plan_sha256=plan_sha, completion_sha256=sha256_file(completion))


def watch(args):
    args.control.mkdir(parents=True, exist_ok=True)
    with ExitStack() as lock:
        try:
            exclusive(lock, args.control / f".{args.shard}_watch.lock")
        except Busy as error:
            print(str(error), flush=True)
            return BUSY
        uuid = None

        def status(state, **detail):
            atomic_json(args.control / f"{args.shard}_watch.json", {
                "state": state, "shard": args.shard, "gpu_uuid": uuid, "utc": now(), **detail,
            })

        try:
            expected = (seq._json(CONFIG)["cuda"]["preferred_uuid"] if args.shard == "original"
                        else qualified.SECOND_A100)
            uuid = cuda.physical_gpu_uuid(args.gpu)
            require(same_uuid(uuid, expected), "watcher is not on its assigned physical A100")
            targets = (args.target,) if args.target is not None else (813, 1005)
            for target in targets:
                published = wait_plan(args, target, uuid, status)
                if published is not None:
                    dispatch(args, target, *published, status)
            status("COMPLETE", target=targets[-1])
            return 0
        except PipelineStopped as error:
            status("STOPPED", reason=str(error))
            return 0
        except Exception as error:
            status("FAILED", reason=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    required = ("control", "parity", "anchor-root", "stage-a", "lease-root", "run-root")
    for name in required:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--shard", required=True, choices=("original", "replacement"))
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--phase-one-review", type=Path)
    parser.add_argument("--target", type=int, choices=(EXTENSION_TARGET,))
    parser.add_argument("--extension-authorization", type=Path)
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--wait-seconds", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--limit-peer-lead", action="store_true")
    args = parser.parse_args()
    if args.poll_seconds < 1 or args.wait_seconds < 0 or args.chunk_size < 1:
        parser.error("invalid watcher polling or chunk bounds")
    if (args.target == EXTENSION_TARGET) != (args.extension_authorization is not None):
        parser.error("--target 1485 and --extension-authorization must be used together")
    for name in (*required, "phase-one-review", "extension-authorization"):
        field = name.replace("-", "_")
        path = getattr(args, field)
        if path is not None:
            setattr(args, field, path.resolve())
    return watch(args)


if __name__ == "__main__":
    raise SystemExit(main())
