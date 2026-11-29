"""Dispatch the frozen three-method study through the existing SSH GPU slots."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SEEDS = (157, 887, 2357, 6101, 12203)
METHODS = ("random", "hybrid", "cw_lcmd")
RUNNER = "scripts.studies.run_qgeognn_cuda_three_methods"


def timestamp():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def save(path, record):
    incoming = path.with_suffix(".next")
    incoming.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(incoming, path)


@contextmanager
def locked(path):
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield handle


@contextmanager
def registry(root):
    with locked(root / "queue.lock"):
        path = root / "queue.json"
        original = path.read_text()
        record = json.loads(original)
        yield record
        if record != json.loads(original):
            save(path, record)


def make_task(method, seed, qualification=None):
    name = f"{method}-{seed}"
    if qualification:
        name = f"qual-{name}-{qualification}"
    return {"name": name, "method": method, "seed": seed,
            "qualification": qualification, "state": "pending", "attempts": []}


def initialize(root, head):
    root.mkdir(parents=True, exist_ok=True)
    with locked(root / "queue.lock"):
        path = root / "queue.json"
        if path.exists():
            raise RuntimeError(f"queue already exists: {path}")
        formal = [make_task(method, seed) for seed in SEEDS for method in METHODS]
        qualifications = [make_task("cw_lcmd", 157, "a"),
                          make_task("hybrid", 157, "a"), make_task("hybrid", 157, "b")]
        save(path, {"created": timestamp(), "git_head": head, "cutoff": None,
                    "enabled_qualifications": [], "admitted": {"random": "prior CUDA audit"},
                    "tasks": formal[:1] + qualifications + formal[1:]})


def try_claim(root, record):
    cutoff = record["cutoff"]
    if cutoff and time.time() >= cutoff - 45:
        return None, None
    for task in record["tasks"]:
        if task["state"] not in ("pending", "running"):
            continue
        ready = record["enabled_qualifications"] if task["qualification"] else record["admitted"]
        if task["method"] not in ready:
            continue
        task_dir = root / "jobs" / task["name"]
        task_dir.mkdir(parents=True, exist_ok=True)
        handle = (task_dir / "claim.lock").open("a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            continue
        return task, handle
    return None, None


def sample(path, gpu):
    command = ["nvidia-smi", "-i", gpu,
               "--query-gpu=timestamp,index,utilization.gpu,memory.used",
               "--format=csv,noheader,nounits"]
    with path.open("a") as output:
        subprocess.run(command, stdout=output, stderr=subprocess.DEVNULL, check=False, timeout=8)


def worker(root, slot):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if not gpu.isdecimal():
        raise RuntimeError("each queue worker requires one physical GPU in CUDA_VISIBLE_DEVICES")
    with (root / f"physical-gpu-{gpu}.lock").open("a") as gpu_lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            with registry(root) as record:
                task, task_lock = try_claim(root, record)
                cutoff = record["cutoff"]
                outstanding = any(t["state"] in ("pending", "running") for t in record["tasks"])
                if task is not None:
                    if task["state"] == "running":
                        task["attempts"][-1].update(state="interrupted", recovered=timestamp())
                    attempt = {"state": "starting", "started": timestamp(), "gpu": int(gpu),
                               "slot": slot, "worker_pid": os.getpid()}
                    task["attempts"].append(attempt)
                    task["state"] = "running"
                    head = record["git_head"]
            if task is None:
                if not outstanding or (cutoff and time.time() >= cutoff - 45):
                    return
                time.sleep(5)
                continue
            with task_lock:
                directory = root / ("qualification" if task["qualification"] else "trajectories") / task["name"]
                job = root / "jobs" / task["name"]
                command = [sys.executable, "-u", "-m", RUNNER,
                           "--method", task["method"], "--seed", str(task["seed"]),
                           "--output", str(directory), "--git-head", head]
                if task["qualification"]:
                    command += ["--rounds", "1", "--qualification"]
                print(timestamp(), task["name"], f"gpu={gpu}", flush=True)
                with (job / "console.log").open("a") as log:
                    log.write(f"{timestamp()} {json.dumps(command)}\n")
                    log.flush()
                    environment = {**os.environ, "GRADIO_ANALYTICS_ENABLED": "False",
                                   "MPLBACKEND": "Agg", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
                    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                             env=environment, pass_fds=(task_lock.fileno(), gpu_lock.fileno()))
                    attempt.update(pid=child.pid, state="running", argv=command, output=str(directory))
                    with registry(root) as record:
                        next(t for t in record["tasks"] if t["name"] == task["name"])["attempts"][-1] = attempt
                    while child.poll() is None:
                        current_cutoff = json.loads((root / "queue.json").read_text())["cutoff"]
                        if current_cutoff and time.time() >= current_cutoff:
                            child.terminate()
                            try:
                                child.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                child.kill()
                            break
                        try:
                            sample(job / "gpu.csv", gpu)
                        except (OSError, subprocess.TimeoutExpired):
                            pass
                        try:
                            child.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            pass
                    exit_code = child.wait()
                with registry(root) as record:
                    item = next(t for t in record["tasks"] if t["name"] == task["name"])
                    expired = record["cutoff"] and time.time() >= record["cutoff"]
                    state = "succeeded" if exit_code == 0 else "pending" if expired else "failed"
                    attempt.update(state="interrupted" if state == "pending" else state,
                                   finished=timestamp(), exit_code=exit_code)
                    item["attempts"][-1], item["state"] = attempt, state
                print(timestamp(), task["name"], state, exit_code, flush=True)


def update(root, args):
    with registry(root) as record:
        if args.action == "enable":
            record["enabled_qualifications"] = sorted(set(record["enabled_qualifications"]) | set(args.method))
        elif args.action == "hold":
            record.setdefault("held_admissions", {})[args.method] = record["admitted"].pop(args.method)
        elif args.action == "release":
            record["admitted"][args.method] = record["held_admissions"].pop(args.method)
        elif args.action == "admit":
            prerequisites = [t for t in record["tasks"] if t["method"] == args.method and t["qualification"]]
            if not prerequisites or any(t["state"] != "succeeded" for t in prerequisites):
                raise RuntimeError("all qualification jobs must succeed before admitting this method")
            record["admitted"][args.method] = args.evidence
        elif args.action == "deadline":
            date = datetime.fromisoformat(args.time)
            if date.tzinfo is None:
                raise ValueError("use an ISO timestamp with timezone")
            record["cutoff"] = date.timestamp()
        elif args.action == "retry":
            task = next(t for t in record["tasks"] if t["name"] == args.task)
            if task["state"] != "failed":
                raise RuntimeError("only failed tasks can be reset")
            task["state"] = "pending"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("init").add_argument("--git-head", required=True)
    commands.add_parser("worker").add_argument("--slot", required=True, type=int)
    commands.add_parser("status")
    commands.add_parser("enable").add_argument("method", choices=METHODS[1:], nargs="+")
    commands.add_parser("hold").add_argument("method", choices=METHODS)
    commands.add_parser("release").add_argument("method", choices=METHODS)
    admit = commands.add_parser("admit")
    admit.add_argument("method", choices=METHODS[1:])
    admit.add_argument("evidence")
    commands.add_parser("deadline").add_argument("time")
    commands.add_parser("retry").add_argument("task")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "init":
        initialize(root, args.git_head)
    elif args.action == "worker":
        worker(root, args.slot)
    elif args.action == "status":
        print((root / "queue.json").read_text(), end="")
    else:
        update(root, args)


if __name__ == "__main__":
    main()
