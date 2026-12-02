"""Drain the single-card V3 queue and seal the next selected common budget."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .switch_gpu_lease_42025 import (
    CONTROL, HANDOFF_RELEASE, LEASE, PACKAGE, PROJECT, ROOT, RUN, TRAIN_RELEASE,
    arguments, count_seals, dead, digest, launch, lifetime, owned, process_state, read, send, wait_dead,
)


def control_process(directory, module, release):
    pid = int((directory / "worker.pid").read_text())
    argv = arguments(pid)
    cwd = ROOT / "releases" / release
    if (not owned(pid, module, directory) or Path(f"/proc/{pid}/cwd").resolve() != cwd
            or argv[argv.index("--lease-root") + 1] != str(LEASE)):
        raise RuntimeError(f"unexpected {module} process for the original CUDA queue")
    return pid, lifetime(pid), argv, cwd


def write(path, state, **fields):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"state": state, "utc": datetime.now(timezone.utc).isoformat(), **fields},
                               indent=2) + "\n")
    temp.replace(path)


def wait_for_window(path, target, pid):
    while True:
        state = read(RUN / "status.json")
        count = state["main_fits"]
        if state["target"] != 813 or state["failures"] or dead(pid):
            raise RuntimeError("original L813 queue is unavailable or needs review")
        if count > target - 5:
            raise RuntimeError(f"too late to safely drain before {target} main fits")
        if count >= target - 10:
            return
        write(path, "WAITING_FOR_BOUNDARY_WINDOW", current_main_fits=count, target_main_fits=target)
        time.sleep(3)


def exact_seals(boundary, target, parity):
    if read(parity)["status"] != "PASS":
        raise RuntimeError("the second A100 is not qualified")
    p1 = CONTROL / "phase_1"
    h = CONTROL / "handoff"
    first = control_process(p1, "supervise", TRAIN_RELEASE)
    follow = control_process(h, "handoff", HANDOFF_RELEASE)
    queue_hash = digest(RUN / "queue_contract.json")
    if read(h / "handoff_status.json")["state"] != "WAITING_FOR_L813":
        raise RuntimeError("the existing handoff is no longer waiting for L813")
    return first, follow, queue_hash


def drain(args):
    target = 315 if args.boundary == 749 else 345
    target_aux = 100 if args.boundary == 749 else 110
    path = args.output / "drain_status.json"
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "drain.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        first, follow, queue_hash = exact_seals(args.boundary, target, args.parity)
        p1_pid, p1_start, phase_argv, release = first
        h_pid, h_start, handoff_argv, h_release = follow
        wait_for_window(path, target, p1_pid)
        send(p1_pid, p1_start, signal.SIGSTOP)
        frozen = True
        stopped = False
        try:
            for _ in range(50):
                if process_state(p1_pid) in {"T", "t"}:
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("unable to freeze the supervisor between its bounded CUDA chunks")
            direct = Path(f"/proc/{p1_pid}/task/{p1_pid}/children")
            workers = [int(item) for item in direct.read_text().split() if not dead(int(item))]
            if len(workers) > 1 or any(not owned(pid, "run_v3", RUN) for pid in workers):
                raise RuntimeError("unexpected child under original V3 supervisor")
            write(path, "DRAINING_ORIGINAL_WORKER", target_main_fits=target)
            while any(not dead(pid) for pid in workers):
                time.sleep(1)
            send(p1_pid, p1_start, signal.SIGTERM)
            send(p1_pid, p1_start, signal.SIGCONT)
            frozen = False
            send(h_pid, h_start, signal.SIGTERM)
            wait_dead([p1_pid, h_pid])
            stopped = True
            counts, _ = count_seals()
            remaining = target - counts.get("main", 0)
            if remaining < 0 or remaining > 10:
                raise RuntimeError(f"drained original queue outside the common boundary window: {counts}")
            if remaining:
                argv = phase_argv.copy()
                argv[argv.index(f"{PACKAGE}.supervise")] = f"{PACKAGE}.run_v3"
                for option in ("--admission", "--control"):
                    index = argv.index(option)
                    del argv[index:index+2]
                argv.extend(("--stop-after-main-fits", str(remaining)))
                environment = {**os.environ, "PYTHONPATH": f"{release}:{PROJECT / 'worktree'}",
                               "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONDONTWRITEBYTECODE": "1",
                               "GRADIO_ANALYTICS_ENABLED": "False", "MPLBACKEND": "Agg",
                               "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"}
                write(path, "SEALING_BOUNDARY_ON_ORIGINAL_A100", additional_main_fits=remaining)
                with (CONTROL / "phase_1/console.log").open("ab") as stream:
                    subprocess.run(argv, cwd=release, env=environment, stdin=subprocess.DEVNULL, stdout=stream,
                                   stderr=subprocess.STDOUT, check=True)
            counts, labels = count_seals()
            state = read(RUN / "status.json")
            if (counts != {"main": target, "auxiliary": target_aux} or labels != {args.boundary: 30}
                    or state["failures"] or digest(RUN / "queue_contract.json") != queue_hash):
                raise RuntimeError("original A100 did not produce 30 exact, legal boundary seals")
            write(path, "BOUNDARY_READY", boundary=args.boundary, counts=counts, label_counts=labels,
                  parity_sha256=digest(args.parity), queue_sha256=queue_hash)
        except Exception as exc:
            if stopped:
                replacement = launch((phase_argv, release), CONTROL / "phase_1")
                supervisor = CONTROL / "phase_1/supervisor.json"
                for _ in range(75):
                    if read(supervisor).get("pid") == replacement.pid:
                        launch((handoff_argv, h_release), CONTROL / "handoff")
                        break
                    if replacement.poll() is not None:
                        break
                    time.sleep(1)
            write(path, "BOUNDARY_BLOCKED", error=str(exc))
            raise
        finally:
            if frozen:
                send(p1_pid, p1_start, signal.SIGCONT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--boundary", type=int, choices=(749, 781), required=True)
    p.add_argument("--parity", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    drain(p.parse_args())


if __name__ == "__main__":
    main()
