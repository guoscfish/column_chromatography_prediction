"""Move only the live 42025 V3 worker from a slot lock to its GPU UUID lock."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import signal
import subprocess
import time


PROJECT = Path("/1/column_chromatography_prediction")
ROOT = PROJECT / "numerical_al_v3_long_horizon_20261129"
RUN = ROOT / "trajectories_a100"
CONTROL = ROOT / "control"
MIGRATION = CONTROL / "lease_migrations/42025_uuid"
SUITE = PROJECT / "formal_cuda/row4g_b32_20261124"
UUID = "GPU-d7f510b8-0381-d595-9a74-3e331f9c4b32"
LEASE = SUITE / "physical_gpu_leases" / UUID
PACKAGE = "studies.active_learning.numerical_al_v3_long_horizon_20261129"
TRAIN_RELEASE = "b0508b37f6d985d1bf88d7f8058d8af3417014d2c1326633844c0c63f6690813"
HANDOFF_RELEASE = "a48c22007b274aeed438f35f5cbd9e13cc964dbb9de758a8b590a8cef979a4f4"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(state, **data):
    tmp = MIGRATION / "status.tmp"
    tmp.write_text(json.dumps({"state": state, "checked_utc": datetime.now(timezone.utc).isoformat(), **data},
                              indent=2) + "\n")
    tmp.replace(MIGRATION / "status.json")


def arguments(pid):
    try:
        return [os.fsdecode(value) for value in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if value]
    except OSError:
        return []


def process_state(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return None


def lifetime(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def owned(pid, module, path):
    argv = arguments(pid)
    return f"{PACKAGE}.{module}" in argv and str(path) in argv


def checked(pid, module, identity, release):
    argv = arguments(pid)
    expected_cwd = ROOT / "releases" / release
    if (not owned(pid, module, identity) or Path(f"/proc/{pid}/cwd").resolve() != expected_cwd
            or argv[argv.index("--lease-root") + 1] != str(SUITE)):
        raise RuntimeError(f"PID {pid} does not match the old V3 {module} control")
    command = argv.copy()
    command[command.index("--lease-root") + 1] = str(LEASE)
    return command, expected_cwd


def send(pid, registered_start, sig):
    try:
        if lifetime(pid) == registered_start:
            os.kill(pid, sig)
    except OSError:
        pass


def dead(pid):
    return process_state(pid) in {None, "Z"}


def wait_dead(pids):
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        if all(dead(pid) for pid in pids):
            return
        time.sleep(0.25)
    raise RuntimeError("old V3 controls did not exit")


def next_fit(worker):
    current = read(RUN / "status.json")
    active = current.get("active")
    if dead(worker) or not active or current.get("status") != "RUNNING":
        return None
    key = active["trajectory"]
    round_index = int(active["source_round"]) + 1
    if not key.replace("-", "").replace("_", "").isalnum() or not 1 <= round_index <= 15:
        raise RuntimeError("unsafe active round identity")
    point = RUN / "rounds" / key / f"round_{round_index:02d}" / "fit_receipt.json"
    deadline = time.monotonic() + 420
    while time.monotonic() < deadline and not dead(worker):
        if point.is_file():
            receipt = read(point)
            if receipt["round"] != round_index or digest(point.parent / "model/best.pt") != receipt["fit"]["checkpoint_sha256"]:
                raise RuntimeError("new boundary receipt failed checkpoint verification")
            return {"trajectory": key, "active_labels": receipt["active_labels"], "sha256": digest(point)}
        time.sleep(0.25)
    return None


def count_seals():
    counts = Counter()
    labels = Counter()
    for route in (RUN / "rounds").iterdir():
        if not route.is_dir():
            continue
        receipts = sorted(route.glob("round_*/fit_receipt.json"))
        if receipts:
            labels[read(receipts[-1])["active_labels"]] += 1
        counts["main"] += sum(not read(path)["reused_stage_a"] for path in receipts)
        counts["auxiliary"] += sum(
            sum(not item["reused"] for item in read(choice)["auxiliary_fits"])
            for choice in route.glob("round_*/selection_receipt.json")
        )
    return dict(counts), dict(labels)


def launch(spec, control):
    command, cwd = spec
    environment = {**os.environ, "PYTHONPATH": f"{cwd}:{PROJECT / 'worktree'}", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                   "PYTHONDONTWRITEBYTECODE": "1", "GRADIO_ANALYTICS_ENABLED": "False", "MPLBACKEND": "Agg",
                   "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2"}
    with (control / "console.log").open("ab") as stream:
        stream.write(f"\n42025 switch to the UUID lock {datetime.now(timezone.utc).isoformat()}\n".encode())
        stream.flush()
        child = subprocess.Popen(command, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=stream, start_new_session=True)
    (control / "worker.pid").write_text(f"{child.pid}\n")
    return child


def main():
    MIGRATION.mkdir(parents=True, exist_ok=True)
    with (MIGRATION / "cutover.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (MIGRATION / "status.json").is_file() and read(MIGRATION / "status.json")["state"] == "COMPLETE":
            return
        gpu_list = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid",
                                           "--format=csv,noheader,nounits"], text=True)
        if ("0", UUID) not in [tuple(x.strip() for x in line.split(",")) for line in gpu_list.splitlines()]:
            raise RuntimeError("42025 does not have the registered V3 GPU")
        if (RUN / "phase_1_completed.json").exists():
            raise RuntimeError("this migration expects the L813 stage to be underway")
        p1, h = CONTROL / "phase_1", CONTROL / "handoff"
        p1_pid = int((p1 / "worker.pid").read_text())
        h_pid = int((h / "worker.pid").read_text())
        train = checked(p1_pid, "supervise", p1, TRAIN_RELEASE)
        follow = checked(h_pid, "handoff", h, HANDOFF_RELEASE)
        if read(h / "handoff_status.json")["state"] != "WAITING_FOR_L813":
            raise RuntimeError("handoff is no longer idle")
        queue = RUN / "queue_contract.json"
        queue_hash = digest(queue)
        LEASE.mkdir(parents=True, exist_ok=True)
        new_lease = LEASE / "physical-gpu-0.lock"
        new_lease.touch(exist_ok=True)
        old_lease = SUITE / "physical-gpu-0.lock"
        if new_lease.stat().st_ino == old_lease.stat().st_ino:
            raise RuntimeError("the per-GPU lock aliases the old lock")
        p1_start, h_start = lifetime(p1_pid), lifetime(h_pid)
        frozen = False
        try:
            send(p1_pid, p1_start, signal.SIGSTOP)
            frozen = True
            for _ in range(30):
                if process_state(p1_pid) in {"T", "t"}:
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("could not freeze the V3 supervisor")
            child_path = Path(f"/proc/{p1_pid}/task/{p1_pid}/children")
            workers = [int(value) for value in child_path.read_text().split() if not dead(int(value))]
            if len(workers) > 1 or any(not owned(pid, "run_v3", RUN) for pid in workers):
                raise RuntimeError("unexpected child process under the V3 supervisor")
            worker_starts = {pid: lifetime(pid) for pid in workers}
            write("DRAINING_TO_NEXT_FIT", old_pids=[p1_pid, h_pid, *workers], lease_root=str(LEASE))
            boundary = next_fit(workers[0]) if workers else None
            for pid, creation in worker_starts.items():
                send(pid, creation, signal.SIGTERM)
            send(p1_pid, p1_start, signal.SIGTERM)
            send(p1_pid, p1_start, signal.SIGCONT)
            frozen = False
            send(h_pid, h_start, signal.SIGTERM)
            wait_dead([p1_pid, h_pid, *workers])
            counts, label_counts = count_seals()
            if digest(queue) != queue_hash:
                raise RuntimeError("the frozen queue changed during the migration")
            write("OLD_V3_LOCK_RELEASED", boundary=boundary, counts=counts, label_counts=label_counts)
            phase1 = launch(train, p1)
            for _ in range(75):
                if read(p1 / "supervisor.json").get("pid") == phase1.pid:
                    break
                if phase1.poll() is not None:
                    raise RuntimeError("replacement V3 supervisor exited")
                time.sleep(1)
            else:
                raise RuntimeError("replacement V3 supervisor did not establish control")
            downstream = launch(follow, h)
            for _ in range(40):
                if read(h / "handoff_status.json").get("pid") == downstream.pid:
                    break
                if downstream.poll() is not None:
                    raise RuntimeError("replacement V3 handoff exited")
                time.sleep(1)
            else:
                raise RuntimeError("replacement V3 handoff did not establish control")
            write("COMPLETE", gpu_uuid=UUID, lease_root=str(LEASE), old_inode=old_lease.stat().st_ino,
                  new_inode=new_lease.stat().st_ino, queue_sha256=queue_hash, counts=counts,
                  label_counts=label_counts, boundary=boundary, supervisor_pid=phase1.pid, handoff_pid=downstream.pid)
        finally:
            if frozen:
                send(p1_pid, p1_start, signal.SIGCONT)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        write("STOPPED_REVIEW_REQUIRED", error=str(error))
        raise
