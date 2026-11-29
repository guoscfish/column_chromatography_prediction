"""Recover the detached CUDA queue on this instance within bounded retry limits."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from scripts.studies import queue_qgeognn_cuda as queue

TRANSIENT_EXIT_CODES = {-15, -9, 75, 137, 143}
MAX_TASK_ATTEMPTS = 2
MAX_SLOT_RESTARTS = 2


def requeue_transient_failures(record):
    retried = []
    for task in record["tasks"]:
        attempts = task["attempts"]
        if (task["state"] == "failed" and 0 < len(attempts) < MAX_TASK_ATTEMPTS
                and attempts[-1]["exit_code"] in TRANSIENT_EXIT_CODES):
            task["state"] = "pending"
            attempts[-1]["retry_queued"] = queue.timestamp()
            retried.append(task["name"])
    return retried


def available_slot(root, gpu):
    with (root / f"physical-gpu-{gpu}.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def start_worker(root, gpu):
    argv = [sys.executable, "-u", "-m", "scripts.studies.queue_qgeognn_cuda",
            "--root", str(root), "worker", "--slot", str(gpu)]
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu),
                   "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    workspace = Path(__file__).resolve().parents[2]
    with (root / f"watchdog-gpu-{gpu}.log").open("a") as log:
        log.write(f"{queue.timestamp()} {json.dumps(argv)}\n")
        log.flush()
        job = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log,
                               stderr=subprocess.STDOUT, cwd=workspace, env=environment,
                               start_new_session=True)
    return job


def stop_expired_attempts(tasks):
    for task in tasks:
        if task["state"] != "running" or not task["attempts"]:
            continue
        attempt = task["attempts"][-1]
        pid = attempt.get("pid")
        argv = attempt.get("argv")
        if not isinstance(pid, int) or pid <= 1 or not argv:
            continue
        try:
            actual = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
            if actual == list(map(os.fsencode, argv)):
                os.kill(pid, signal.SIGTERM)
        except FileNotFoundError:
            pass
        except ProcessLookupError:
            pass


def monitor(root):
    status_file = root / "watchdog.json"
    state = {"pid": os.getpid(), "hostname": os.uname().nodename, "started": queue.timestamp(),
             "state": "monitoring", "automatic_task_attempt_limit": MAX_TASK_ATTEMPTS,
             "slot_restart_limit": MAX_SLOT_RESTARTS, "slot_restarts": {"0": [], "1": []}}
    children = {}
    while True:
        with queue.registry(root) as record:
            cutoff = record["cutoff"]
            remaining = cutoff - time.time() if cutoff else None
            draining = remaining is not None and remaining <= 45
            if remaining is not None and remaining <= 0:
                stop_expired_attempts(record["tasks"])
                state["state"] = "lease_cutoff"
            else:
                if not draining:
                    for name in requeue_transient_failures(record):
                        print(queue.timestamp(), "requeued after transient exit", name, flush=True)
                active = any(t["state"] == "running" or (
                    t["state"] == "pending"
                    and t["method"] in (record["enabled_qualifications"] if t["qualification"] else record["admitted"])
                ) for t in record["tasks"])
                if not active:
                    state["state"] = "queue_idle_or_finished"
        if state["state"] != "monitoring":
            queue.save(status_file, state)
            return

        for gpu in (0, 1):
            if gpu in children and children[gpu].poll() is not None:
                state["slot_restarts"][str(gpu)][-1]["exit_code"] = children.pop(gpu).returncode
            restarts = state["slot_restarts"][str(gpu)]
            if draining or gpu in children or len(restarts) >= MAX_SLOT_RESTARTS or not available_slot(root, gpu):
                continue
            child = start_worker(root, gpu)
            children[gpu] = child
            restarts.append({"pid": child.pid, "started": queue.timestamp()})
            print(queue.timestamp(), f"replacement worker for gpu={gpu}", child.pid, flush=True)
        state["checked"] = queue.timestamp()
        queue.save(status_file, state)
        time.sleep(min(20, max(0.5, remaining)) if remaining is not None else 20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "watchdog.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor(root)


if __name__ == "__main__":
    main()
