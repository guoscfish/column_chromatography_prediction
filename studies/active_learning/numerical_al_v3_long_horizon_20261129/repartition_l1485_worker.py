"""Run a reassigned V3 seed on its admitted A100 through L1485."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
import subprocess
import sys
import time

import torch

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from . import parallel_seed_worker as parent_worker
from .extension_contract import EXTENSION_TARGET
from .parallel_seed_worker import BUSY, Busy, cuda, exclusive, require, same_uuid
from .parallel_worker_watch import STOP_FILES, PipelineStopped, check_shard_completion, check_stop
from .run_v3 import CONFIG, METHODS, now


MODULE = f"{__package__}.repartition_l1485_worker"
SHARDS = ("original_157", "replacement_887", "third_2357")
THIRD_A100 = "GPU-ddb75af5-60b6-2a55-cdb6-28a0087f182e"
PATH_ARGS = ("plan", "parent-plan", "parity", "third-parity", "extension-authorization",
             "anchor-root", "stage-a", "lease-root", "output")


def active_plan(root):
    return root / "parallel/repartition/active_1485.json"


def shard_directory(root, plan_sha, shard):
    return active_plan(root).parent / plan_sha / shard


def run(args):
    from .repartition_control import verify_published_plan

    parent_worker.verify_release_paths(args.output, args.stage_a, args.anchor_root, args.lease_root)
    parent_worker.check_inputs()
    plan, plan_sha = verify_published_plan(
        args.output, args.plan, args.parent_plan, args.extension_authorization, args.parity, args.third_parity,
    )
    assignment = next(shard for shard in plan["shards"] if shard["name"] == args.shard)
    uuid = cuda.physical_gpu_uuid(args.gpu)
    require(same_uuid(uuid, assignment["gpu_uuid"]), "physical GPU does not match the published reassignment")

    queue = seq._json(args.output / "queue_contract.json")
    stage = parent_worker.verify_release(args.output, args.stage_a, queue)
    parent_plan = seq._json(args.parent_plan)
    proof = parent_worker.verify_parity(args.parity, parent_plan["parity_receipt_sha256"],
                                        plan["source_queue_sha256"], queue)
    prior_shard = args.output / "parallel" / plan["parent_plan_sha256"] / "original"
    historical_worker = seq._json(prior_shard / "worker_contract.json")["worker_source_sha256"]
    require(sha256_file(Path(parent_worker.__file__)) == historical_worker,
            "reassigned worker must use the exact historical trajectory implementation")
    parent_worker.verify_boundary(args.output, plan)

    cuda.bind_cuda_before_runtime(args.gpu)
    legacy = cuda.legacy_adapter()
    directory = shard_directory(args.output, plan_sha, args.shard)
    try:
        with ExitStack() as guard:
            exclusive(guard, args.output / ".worker.lock", mode=fcntl.LOCK_SH)
            exclusive(guard, prior_shard / ".worker.lock", mode=fcntl.LOCK_SH)
            exclusive(guard, directory / ".worker.lock")
            for seed in assignment["seeds"]:
                for method in METHODS:
                    guard_path = args.output / "parallel/trajectory_locks" / f"{method}-{seed}.lock"
                    exclusive(guard, guard_path)
            try:
                guard.enter_context(cuda.physical_gpu_lease(args.lease_root, args.gpu))
            except RuntimeError as error:
                if "has an active" not in str(error):
                    raise
                raise Busy(str(error)) from error

            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, assignment["gpu_uuid"])
            require(
                packages == stage["packages"] and torch.cuda.get_device_name(device) == stage["gpu"]
                and list(torch.cuda.get_device_capability(device)) == proof["device_capability"]
                and torch.version.cuda == proof["cuda"] and torch.backends.cudnn.version() == proof["cudnn"]
                and torch.are_deterministic_algorithms_enabled(),
                "reassigned worker does not match the qualified CUDA runtime",
            )
            declaration = {
                "plan_sha256": plan_sha,
                "parent_plan_sha256": plan["parent_plan_sha256"],
                "shard": assignment["name"],
                "gpu_uuid": uuid,
                "target": plan["target"],
                "boundary_labels": plan["boundary_labels"],
                "seeds": assignment["seeds"],
                "worker_source_sha256": sha256_file(Path(__file__)),
                "parity_receipt_sha256": assignment["qualification_sha256"],
                "extension_authorization_sha256": plan["extension_authorization_sha256"],
            }
            seq._write_json_once(directory / "worker_contract.json", declaration)
            with parent_worker.extension_budget_scope(), legacy.cuda_adapter(device):
                return parent_worker.run_chunk(args, plan, stage, assignment, directory, declaration)
    except Busy as error:
        print(f"V3 reassigned shard busy: {error}", flush=True)
        return BUSY


def worker_command(args):
    command = [sys.executable, "-m", MODULE, "--shard", args.shard, "--gpu", str(args.gpu)]
    for flag in PATH_ARGS:
        command.extend((f"--{flag}", str(getattr(args, flag.replace("-", "_")))))
    if args.stop_after_main_fits is not None:
        command.extend(("--stop-after-main-fits", str(args.stop_after_main_fits)))
    for path in args.stop_file:
        command.extend(("--stop-file", str(path)))
    return command


def watch(args):
    control = args.watch_control
    control.mkdir(parents=True, exist_ok=True)
    args.stop_file = [*args.stop_file, *(control / name for name in STOP_FILES)]
    with ExitStack() as guard:
        try:
            exclusive(guard, control / f".{args.shard}_watch.lock")
        except Busy as error:
            print(str(error), flush=True)
            return BUSY
        uuid = None

        def status(state, **fields):
            atomic_json(control / f"{args.shard}_watch.json", {
                "state": state, "shard": args.shard, "gpu_uuid": uuid, "target": EXTENSION_TARGET,
                "utc": now(), **fields,
            })

        try:
            uuids = {
                "original_157": seq._json(CONFIG)["cuda"]["preferred_uuid"],
                "replacement_887": parent_worker.qualified.SECOND_A100,
                "third_2357": THIRD_A100,
            }
            uuid = cuda.physical_gpu_uuid(args.gpu)
            require(same_uuid(uuid, uuids[args.shard]), "watcher is on the wrong physical A100")
            active = active_plan(args.output)
            command = worker_command(args)
            while True:
                check_stop(control)
                if any(path.exists() for path in args.stop_file):
                    raise PipelineStopped("cooperative stop requested")
                if not args.plan.is_file() or not active.is_file():
                    status("WAITING_FOR_PLAN")
                    time.sleep(args.poll_seconds)
                    continue
                digest = sha256_file(args.plan)
                require(seq._json(active) == {"plan_sha256": digest}, "published reassignment pin differs")
                plan = seq._json(args.plan)
                shard = next(item for item in plan["shards"] if item["name"] == args.shard)
                require(same_uuid(uuid, shard["gpu_uuid"]), "published reassignment differs from watcher GPU")
                directory = shard_directory(args.output, digest, args.shard)
                completion = directory / "completed.json"
                if check_shard_completion(completion, EXTENSION_TARGET, digest, shard):
                    status("COMPLETE", plan_sha256=digest, completion_sha256=sha256_file(completion))
                    return 0
                if not all(path.is_file() for path in (args.parity, args.third_parity, args.extension_authorization)):
                    status("WAITING_FOR_PLAN_EVIDENCE", plan_sha256=digest)
                    time.sleep(args.poll_seconds)
                    continue
                status("RUNNING_SHARD_CHUNK", plan_sha256=digest)
                with (control / f"{args.shard}_L{EXTENSION_TARGET}.log").open("a") as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
                if result.returncode == BUSY:
                    status("WAITING_FOR_GPU", plan_sha256=digest)
                    time.sleep(args.poll_seconds)
                    continue
                require(result.returncode == 0, f"reassigned worker exited {result.returncode}")
                if not completion.is_file():
                    snapshot = seq._json(directory / "status.json")
                    require(snapshot["plan_sha256"] == digest and snapshot["status"] == "PAUSED",
                            "reassigned worker exited without a sealed segment or a paused round")
        except PipelineStopped as error:
            status("STOPPED", reason=str(error))
            return 0
        except Exception as error:
            status("FAILED", reason=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in PATH_ARGS:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--shard", choices=SHARDS, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--watch-control", type=Path)
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--stop-after-main-fits", type=int)
    parser.add_argument("--stop-file", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.poll_seconds < 1 or (args.stop_after_main_fits is not None and args.stop_after_main_fits < 1):
        parser.error("poll interval and any fit chunk limit must be positive")
    for name in (*PATH_ARGS, "watch-control"):
        field = name.replace("-", "_")
        value = getattr(args, field)
        if value is not None:
            setattr(args, field, value.resolve())
    args.stop_file = [path.resolve() for path in args.stop_file]
    args.limit_peer_lead = False
    return watch(args) if args.watch_control is not None else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
