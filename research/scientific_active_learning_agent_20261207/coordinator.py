"""Resume exact scientific policy rounds within the approved provider and EIT lease limits."""

from argparse import ArgumentParser
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path, PurePosixPath
import math
import subprocess
import sys
from time import sleep, time
from types import SimpleNamespace

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import dumps, file_digest, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.response_schema import parse_response
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import round_lock

from . import budget_amendments as budget, funded_continuation as funded, funding_renewal, recovered_gateway as recovered, relay
from .provider_jobs import MAX_ROUNDS, SEEDS, SHA256, job_identity

MODULE = "research.scientific_active_learning_agent_20261207"
METHODS = ("P1", "H1", "A1")
TRAJECTORY_METHOD = {"P1": "P1", "H1": "H1", "A1": "A1-adaptive-scientific-v1"}
APPROVED_CALLS = 45
APPROVED_SPEND = Decimal(72)
BATCH_SIZE = 32
INITIAL_LABELS = 333
EIT_POLL_SECONDS = 12


@dataclass(frozen=True)
class Cell:
    method: str
    seed: int
    round: int

    @property
    def scope(self):
        return {"method": self.method, "seed": self.seed, "round": self.round}

    @property
    def key(self):
        return f"{self.method}-{self.seed}"

    @property
    def order(self):
        return self.round, SEEDS.index(self.seed), METHODS.index(self.method)


@dataclass(frozen=True)
class Action:
    kind: str
    cell: Cell
    priority: int
    job_id: str | None = None


def _cell(identity):
    return Cell(identity.method, identity.seed, identity.round)


def _verified_round(root, method, seed, index):
    previous, current = root / f"round_{index:02d}", root / f"round_{index + 1:02d}"
    selection_path = previous / "selection_receipt.json"
    required = [selection_path, previous / "reveal_receipt.json", current / "fit_receipt.json",
                current / "observed_feedback.json", current / "llm_state.json", current / "memory.json"]
    if method == "A1":
        required.extend((previous / "sealed.json", previous / "decision_memory.json"))
    if not all(path.is_file() for path in required):
        return False
    selection, reveal, fit = map(read, required[:3])
    expected_method = TRAJECTORY_METHOD[method]
    for receipt, expected_round in ((selection, index), (reveal, index), (fit, index + 1)):
        if (receipt.get("seed"), receipt.get("method"), receipt.get("round"), receipt.get("test_truth_access_count")) != (
            seed, expected_method, expected_round, 0
        ):
            raise ValueError("worker receipt does not bind the reported trajectory")
    label_access = reveal.get("label_access", {})
    identifiers = selection.get("outgoing_ids", [])
    checkpoint = fit.get("fit", {}).get("checkpoint_sha256", "")
    if (len(identifiers) != BATCH_SIZE or len(set(identifiers)) != BATCH_SIZE
            or reveal.get("selection_receipt_sha256") != file_digest(selection_path)
            or label_access.get("requested_rows") != BATCH_SIZE or label_access.get("purpose") != "after_acquisition_fit"
            or label_access.get("roles") != "u0" or label_access.get("acquisitions_frozen") is not True
            or not fit.get("validation", {}).get("all_outputs_finite") or not SHA256.fullmatch(checkpoint)
            or fit.get("active_labels") != INITIAL_LABELS + BATCH_SIZE * (index + 1)):
        raise ValueError("worker selection, label access or refit receipt does not bind the claimed B32")
    if method == "A1":
        seal = read(previous / "sealed.json")
        if (seal.get("status"), seal.get("round"), seal.get("fit_sha256"), seal.get("active_labels")) != (
            "SEALED", index, checkpoint, fit["active_labels"]
        ):
            raise ValueError("A1 completion does not bind the fitted checkpoint")
    return True


def inspect_experiment(experiment, *, parity_path=None, gpu_uuid=None):
    """Return only actual receipt lineage and paid-outbox metadata from EIT."""
    outbox = experiment / "outbox"
    if not outbox.is_dir():
        raise ValueError("scientific experiment outbox is absent")
    hardware = experiment / "hardware"
    device_parity = hardware / gpu_uuid / "hardware_parity.json" if gpu_uuid else None
    selected = parity_path or (device_parity if device_parity and device_parity.is_file()
                               else hardware / "hardware_parity.json")
    parity = read(selected)
    if (parity.get("status"), parity.get("seeds"), parity.get("passed_seeds"), parity.get("test_truth_access_count")) != (
        "PASS", list(SEEDS), list(SEEDS), 0
    ):
        raise ValueError("the common five-seed P0 hardware parity is unavailable")
    if gpu_uuid and parity.get("gpu_uuid") != gpu_uuid:
        raise ValueError("hardware parity receipt is bound to a different EIT GPU")
    cells = {}
    for method in METHODS:
        for seed in SEEDS:
            root = experiment / "trajectories" / f"{TRAJECTORY_METHOD[method]}-{seed}"
            count = 0
            for index in range(MAX_ROUNDS[method]):
                if not _verified_round(root, method, seed, index):
                    break
                count += 1
            cells[f"{method}-{seed}"] = count
    jobs = {}
    for path in sorted(outbox.glob("*/request.json")):
        identity = job_identity(path.parent.name)
        request_sha = file_digest(path)
        response = path.with_name("provider_reply.json")
        record = {"request_sha256": request_sha, "reply": None, "reply_sha256": None,
                  "invalid": any(path.with_name(name).is_file() for name in ("validation.json", "validation_failure.json"))}
        if response.is_file():
            value = read(response)
            relay._verified_reply(identity.name, request_sha, value)
            record.update(reply=value["status"], reply_sha256=file_digest(response))
        jobs[identity.name] = record
    return {"gpu_uuid": parity["gpu_uuid"], "hardware_parity_sha256": file_digest(selected),
            "completed": cells, "jobs": jobs}


def _journal(journal):
    archive = recovered.rows(journal)
    reservations = {row["job_id"]: row["request_sha256"] for row in archive}
    terminals = {row["job_id"]: row["paid_response_sha256"] for row in archive}
    for record in journal.glob("jobs/*/reservation.json"):
        name = job_identity(record.parent.name).name
        saved = read(record)
        if saved["job_id"] != name or not SHA256.fullmatch(saved["request_sha256"]):
            raise ValueError("paid journal reservation is inconsistent")
        reservations[name] = saved["request_sha256"]
        terminal = record.with_name("provider_reply.json")
        if terminal.is_file():
            relay._verified_reply(name, saved["request_sha256"], read(terminal))
            terminals[name] = file_digest(terminal)
    return reservations, terminals


def _in_worklist(cell, auth):
    spec = auth["methods"].get(cell.method)
    return spec is not None and cell.seed in spec["seeds"] and cell.round < spec["rounds"]


def _pending_action(cell, bucket, outbox, reservations, terminals, *, allow_paid, remaining_calls):
    """Follow actual worker requests. A remote validation repair outranks revisiting its parent."""
    for name, item in bucket.items():
        if name in terminals and terminals[name] != item["reply_sha256"]:
            if item["reply_sha256"] is not None:
                raise ValueError("EIT and local paid reply bytes disagree")
            return Action("sync", cell, 0, name)

    if any(name in reservations and name not in terminals for name in bucket):
        return None
    if not bucket:
        return Action("worker", cell, 4) if allow_paid else None
    final = "final" if cell.method == "A1" else "submit"
    job_names = sorted(bucket, key=lambda name: (
        job_identity(name).phase != final,
        {None: 2, "retry": 1, "repair": 0}[job_identity(name).suffix],
    ))
    name = job_names[0]
    item = bucket[name]
    identity = job_identity(name)
    if item["reply"] is None:
        if not allow_paid:
            return None
        if identity.phase == "plan" and identity.suffix is None and remaining_calls < 2:
            return None
        path = outbox / name / "request.json"
        return Action("dispatch" if path.is_file() else "sync", cell, 2 + (identity.phase == "plan" and identity.suffix is None), name)
    if item["reply"] == "completed" and not (item["invalid"] and identity.suffix == "repair"):
        return Action("worker", cell, 1, name)
    return None


def choose_action(snapshot, outbox, journal, auth, *, paid_possible, stalled_workers=()):
    """Choose one scoped action from immutable remote and local evidence."""
    from .provider_stops import active_provider_stop, isolated_cells

    reservations, terminals = _journal(journal)
    stopped = active_provider_stop(journal) is not None
    isolated = {Cell(*record["cell"]) for record in isolated_cells(journal)}
    unresolved = set(reservations) - terminals.keys()
    if len(unresolved) > 1:
        raise RuntimeError("multiple unresolved physical attempts require reconciliation")
    if unresolved:
        name = next(iter(unresolved))
        identity = job_identity(name)
        cell = _cell(identity)
        saved = journal / "jobs" / name
        reservation = read(saved / "reservation.json")
        if reservation.get("kind") == "formal_exact_replay":
            original = snapshot["jobs"].get(identity.primary)
            plan = journal / "exact_replays" / f"{identity.primary}.json"
            if (cell not in isolated or not _in_worklist(cell, auth) or not original
                    or original["request_sha256"] != reservations[name]
                    or not plan.is_file() or file_digest(plan) != reservation.get("exact_replay_sha256")):
                raise ValueError("outstanding exact replay does not bind its original isolated live request")
            # Only the explicit gateway replay command may reconcile this physical attempt.
        else:
            remote = snapshot["jobs"].get(name)
            if cell in isolated or not _in_worklist(cell, auth) or not remote or remote["request_sha256"] != reservations[name]:
                raise ValueError("outstanding paid reservation does not bind its exact live request")
            if all((saved / key).is_file() for key in ("raw_provider_response.json", "raw_provider_receipt.json")):
                path = outbox / name / "request.json"
                if path.is_file() and file_digest(path) != reservations[name]:
                    raise ValueError("local recovery bytes differ from the exact paid reservation")
                return Action("recover" if path.is_file() else "sync", cell, 0, name)
    buckets = {}
    for name, item in snapshot["jobs"].items():
        cell = _cell(job_identity(name))
        if cell in isolated or not _in_worklist(cell, auth) or cell.round != snapshot["completed"][cell.key]:
            continue
        local = outbox / name / "request.json"
        if local.is_file() and file_digest(local) != item["request_sha256"]:
            raise ValueError("mirror request bytes differ from the live EIT outbox")
        if item["reply"] is not None and (name not in terminals or terminals[name] != item["reply_sha256"]):
            raise ValueError("remote reply has no matching terminal in the cumulative paid journal")
        buckets.setdefault(cell, {})[name] = item
    remaining_calls = auth["max_physical_attempts"] - len(reservations)
    allowed = paid_possible and not stopped and not unresolved and remaining_calls > 0
    actions = []
    for method in METHODS:
        for seed in SEEDS:
            key = f"{method}-{seed}"
            cell = Cell(method, seed, snapshot["completed"][key])
            if cell in isolated or not _in_worklist(cell, auth):
                continue
            action = _pending_action(cell, buckets.get(cell, {}), outbox, reservations, terminals,
                                     allow_paid=allowed, remaining_calls=remaining_calls)
            if action and action not in stalled_workers:
                actions.append(action)
    if not actions:
        return None
    # Delivered replies and ready refits can finish safely before another paid call.
    return min(actions, key=lambda action: (
        action.priority if action.priority <= 1 else 2,
        action.cell.round, action.priority, *action.cell.order[1:],
    ))


def _ssh(args, remote, *, timeout):
    try:
        return subprocess.run(relay.ssh_command(args.ssh_port, remote), capture_output=True,
                              text=True, check=True, timeout=timeout).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(relay._exchange_failure(error)) from None


def _remote_snapshot(args, deadline):
    remote = ["env", f"PYTHONPATH={':'.join(args.remote_pythonpath)}", str(args.remote_python),
              "-m", MODULE + ".coordinator", "inspect", "--experiment", str(args.remote_study / "experiment"),
              "--verify-gpu", args.gpu_uuid]
    if args.hardware_parity_path:
        remote.extend(["--hardware-parity-path", str(args.hardware_parity_path)])
    remaining = deadline - time()
    if remaining <= 0:
        raise RuntimeError("EIT lease elapsed before snapshot")
    snapshot = parse_response(_ssh(args, remote, timeout=min(remaining, 45)))
    if (not isinstance(snapshot, dict) or snapshot.get("gpu_uuid") != args.gpu_uuid
            or not SHA256.fullmatch(snapshot.get("hardware_parity_sha256", ""))
            or set(snapshot.get("completed", {})) != {f"{m}-{s}" for m in METHODS for s in SEEDS}
            or not isinstance(snapshot.get("jobs"), dict)):
        raise ValueError("live snapshot does not bind the declared EIT GPU and cohort")
    return snapshot


def _worker_state(snapshot, cell):
    return snapshot["completed"][cell.key], {
        name: item for name, item in snapshot["jobs"].items() if _cell(job_identity(name)) == cell
    }


def _run_worker(args, cell, deadline):
    remaining = deadline - time()
    if remaining <= 150:
        return "WAITING_FOR_LEASE_WINDOW"
    remote = ["bash", str(args.remote_worker), str(args.remote_study), str(args.remote_overlay),
              str(args.remote_frozen), str(args.remote_pilot), args.gpu_uuid, str(deadline),
              cell.method.lower(), str(cell.seed), str(cell.round)]
    # The remote worker's trap releases the launch pause. Its own lease controls training.
    _ssh(args, remote, timeout=remaining + 5)
    return "WORKER_RETURNED"


def _run_paid(args, action, auth_sha, deadline):
    from . import gateway
    from .provider_stops import active_provider_stop, same_cell_isolated

    if file_digest(args.authorization) != auth_sha:
        raise ValueError("paid authorization changed during coordination")
    if same_cell_isolated(args.journal, job_identity(action.job_id)):
        raise ValueError("isolated acquisition cell cannot be sent again")
    bound, _ = gateway._active_authorization(args.journal)
    command = [sys.executable, "-m", MODULE + ".gateway", "dispatch", "--outbox", str(args.outbox),
               "--journal", str(args.journal), "--authorization", str(args.authorization),
               "--qualification", str(args.qualification), "--model-lock", str(args.model_lock),
               "--deadline-unix", str(deadline), "--job-id", action.job_id]
    selected = gateway.load_authorization(args.authorization)
    if budget.CHECKPOINT in selected:
        if bound != selected:
            return "AUTHORIZATION_SUPERSEDED"
        command.append("--refresh-live-balance")
    elif bound != selected:
        command.append("--extend-authorization")
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode == funded.FUNDING_UNAVAILABLE_EXIT:
        return "FUNDED_BALANCE_UNAVAILABLE"
    if result.returncode == recovered.CREDENTIAL_UNAVAILABLE_EXIT:
        return "RECOVERED_CREDENTIAL_UNAVAILABLE"
    if result.returncode:
        if active_provider_stop(args.journal) is not None:
            return "PROVIDER_STOP"
        raise RuntimeError(f"paid gateway stopped on {action.job_id}; inspect the private journal")
    local = args.journal / "jobs" / action.job_id / "provider_reply.json"
    return "TERMINAL" if local.is_file() else "WAITING_FOR_GATEWAY"


def dispatch_loop(args):
    from . import gateway
    from .provider_stops import active_provider_stop

    auth_sha = file_digest(args.authorization)
    auth = gateway.load_authorization(args.authorization)
    if file_digest(args.authorization) != auth_sha:
        raise ValueError("paid authorization changed during validation")
    gateway.load_route(auth, args.qualification, args.model_lock)
    if budget.CHECKPOINT not in auth and (
        auth["max_physical_attempts"] > APPROVED_CALLS or Decimal(auth["max_spend_units"]) > APPROVED_SPEND
    ):
        raise ValueError("authorization exceeds the approved 45-call/72-unit cumulative ceiling")
    profile = read(gateway.provider.PROFILE)
    config = gateway.replace(gateway.TransportConfig(**profile["transport"]), wire_mode=gateway.WIRE_MODE)
    timeouts = gateway.request_timeouts(profile)
    call_window = math.ceil(timeouts.total_seconds + timeouts.bridge_margin_seconds)
    # A reservation needs both a verified account window and enough EIT lease for the reply.
    paid_deadline = min(args.deadline_unix, auth["authorization_expires_unix"])
    pulse = args.journal / "coordinator"
    with round_lock(pulse):
        if budget.CHECKPOINT in auth and gateway._active_authorization(args.journal)[0] != auth:
            raise ValueError("bind the exact funded authorization before starting the coordinator")
        renewal = None
        if budget.RENEWAL in auth.get(budget.CHECKPOINT, {}):
            renewal = funding_renewal.load(args.journal, auth)
            funding_renewal.require_runtime(renewal, port=args.ssh_port, gpu_uuid=args.gpu_uuid,
                                            deadline=args.deadline_unix)
        worker_attempts = {}
        while time() < args.deadline_unix:
            snapshot = _remote_snapshot(args, args.deadline_unix)
            if renewal is not None:
                funding_renewal.require_runtime(renewal, port=args.ssh_port, gpu_uuid=args.gpu_uuid,
                                                deadline=args.deadline_unix, snapshot=snapshot)
            rows, used = gateway.accounting(args.journal)
            reserve = gateway.worst_observed_reservation(args.journal, gateway._upper_billing(auth), config)
            can_dispatch = (
                time() + call_window < paid_deadline
                and len(rows) < auth["max_physical_attempts"]
                and used + reserve <= Decimal(auth["max_spend_units"])
            )
            stalled = {attempt for attempt, proof in worker_attempts.items()
                       if proof == _worker_state(snapshot, attempt.cell)}
            action = choose_action(snapshot, args.outbox, args.journal, auth, paid_possible=can_dispatch,
                                   stalled_workers=stalled)
            if action is None:
                if any(not row["terminal"] for row in rows):
                    state = "WAITING_FOR_RESERVED_REQUEST"
                elif all(snapshot["completed"][f"{method}-{seed}"] >= item["rounds"]
                         for method, item in auth["methods"].items() for seed in item["seeds"]):
                    state = "WORKLIST_COMPLETE"
                elif stalled:
                    state = "WORKER_RETURNED_WITHOUT_NEW_RECEIPT"
                elif active_provider_stop(args.journal) is not None:
                    state = "PROVIDER_STOP"
                elif len(rows) >= auth["max_physical_attempts"] or used + reserve > Decimal(auth["max_spend_units"]):
                    state = "PAID_SCOPE_EXHAUSTED"
                elif time() + call_window >= paid_deadline:
                    state = "WAITING_FOR_LEASE_WINDOW"
                else:
                    state = "NO_ELIGIBLE_ACTION"
                print(dumps({"status": state, "completed": snapshot["completed"], "physical_attempts": len(rows),
                             "budget_charge_units": str(used)}), flush=True)
                if args.once or state != "WAITING_FOR_RESERVED_REQUEST":
                    return
                sleep(EIT_POLL_SECONDS)
                continue
            label = {"action": action.kind, **action.cell.scope, "job_id": action.job_id}
            if action.kind == "sync":
                transfer = SimpleNamespace(**vars(args))
                transfer.remote_outbox = args.remote_study / "experiment" / "outbox"
                result = relay.sync(transfer, action.cell.scope)
            elif action.kind in ("dispatch", "recover"):
                result = _run_paid(args, action, auth_sha, paid_deadline)
            else:
                worker_attempts[action] = _worker_state(snapshot, action.cell)
                result = _run_worker(args, action.cell, args.deadline_unix)
            print(dumps({**label, "status": result}), flush=True)
            if args.once or result in (
                "WAITING_FOR_LEASE_WINDOW", "WAITING_FOR_GATEWAY", "FUNDED_BALANCE_UNAVAILABLE",
                "AUTHORIZATION_SUPERSEDED", "RECOVERED_CREDENTIAL_UNAVAILABLE",
            ):
                return


def main():
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    inspector = sub.add_parser("inspect")
    inspector.add_argument("--experiment", type=Path, required=True)
    inspector.add_argument("--verify-gpu")
    inspector.add_argument("--hardware-parity-path", type=Path)
    runner = sub.add_parser("run")
    for key in ("outbox", "journal", "authorization", "qualification", "model-lock"):
        runner.add_argument("--" + key, type=Path, required=True)
    for key in ("remote-study", "remote-overlay", "remote-frozen", "remote-pilot", "remote-python",
                "remote-worker"):
        runner.add_argument("--" + key, type=PurePosixPath, required=True)
    runner.add_argument("--remote-pythonpath", action="append", required=True)
    runner.add_argument("--gpu-uuid", required=True)
    runner.add_argument("--hardware-parity-path", type=PurePosixPath)
    runner.add_argument("--ssh-port", type=int, default=42023)
    runner.add_argument("--deadline-unix", type=int, required=True)
    runner.add_argument("--once", action="store_true")
    args = cli.parse_args()
    if args.mode == "inspect":
        snapshot = inspect_experiment(args.experiment, parity_path=args.hardware_parity_path, gpu_uuid=args.verify_gpu)
        if args.verify_gpu:
            visible = subprocess.run(
                ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", "0"],
                capture_output=True, text=True, check=True, timeout=10,
            ).stdout.strip()
            if visible != args.verify_gpu or snapshot["gpu_uuid"] != visible:
                raise RuntimeError("current EIT GPU does not match the qualified lease device")
        print(dumps(snapshot))
        return
    paths = (args.remote_study, args.remote_overlay, args.remote_frozen, args.remote_pilot,
             args.remote_python, args.remote_worker)
    if (not all(path.is_absolute() for path in paths)
            or args.hardware_parity_path is not None and not args.hardware_parity_path.is_absolute()
            or not all(PurePosixPath(path).is_absolute() and ":" not in path for path in args.remote_pythonpath)
            or not 1 <= args.ssh_port <= 65535 or not args.gpu_uuid.startswith("GPU-")):
        cli.error("use absolute EIT paths, an approved GPU UUID and the verified SSH port")
    dispatch_loop(args)


if __name__ == "__main__":
    main()
