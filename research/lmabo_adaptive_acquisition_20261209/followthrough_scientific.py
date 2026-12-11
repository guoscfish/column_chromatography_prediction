"""Coordinate the authorized N-origin short window through its immutable receipts."""

import argparse
import ast
import json
from pathlib import Path, PurePosixPath
import shlex
from subprocess import CalledProcessError, run
import time

from . import live_scientific as api, scientific_relay as relay
from .preflight import SEEDS


def job_path(args, seed, round_index, repair=False):
    job = f"lmabo-n-scientific-{seed}-r{round_index}" + ("-repair" if repair else "")
    return args.outbox / job / "request.json"


def billing(args, request):
    name = request.parent.name
    physical_jobs = (name, name + "-transport-recovery")
    required = set()
    for physical in physical_jobs:
        folder = args.journal / "jobs" / physical
        if not (folder / "reservation.json").is_file():
            continue
        attempt = folder / "attempt_reply.json"
        outcome = json.loads(attempt.read_bytes()) if attempt.is_file() else {}
        if (outcome.get("status") == "stopped" and outcome.get("safe_retry") is True
                and outcome.get("ambiguous") is False):
            # The gateway permits this provably retryable failure to retain
            # its provisional hold while requiring all other actual debits.
            continue
        required.add(physical)
    for _ in range(12):
        ledger = api.reconcile(args.journal, args.scope, args.route_release, request)
        posted = {item["physical_job_id"] for item in ledger["debits"]}
        if ledger["status"] == "RECONCILED" and required <= posted:
            return ledger
        time.sleep(15)
    pending = ", ".join(sorted(required - posted)) or name
    raise RuntimeError(f"provider debit still pending for {pending}")


def advance(args, seed):
    remote = f"{args.gpu_command} --seeds {seed}"
    # The qualified GPU entry can take more than the basic relay I/O timeout.
    invocation = ["ssh", "-i", str(args.identity), "-p", str(args.port),
                  "-o", f"HostKeyAlias={args.host_key_alias}", "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
                  "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no", "-o", "ConnectTimeout=7",
                  "-o", "ServerAliveInterval=25", args.server, shlex.join(["bash", "-c", remote])]
    result = run(invocation, capture_output=True, text=True, timeout=420)
    if result.returncode:
        print(result.stderr[-3500:], flush=True)
        raise CalledProcessError(result.returncode, invocation)
    last = ast.literal_eval(result.stdout.splitlines()[-1])
    if (last["seed"] != seed or last["round"] not in (3, 4, 5)
            or last["status"] not in ("COMPLETE", "WAITING_FOR_PROPOSAL", "WAITING_FOR_REPAIR",
                                      "WAITING_FOR_COMPUTE_LEASE", "UNAVAILABLE_TRANSPORT", "SCIENTIFIC_REJECTED")):
        raise ValueError("unexpected Scientific compute status")
    print(json.dumps(last, sort_keys=True), flush=True)
    return last


def run_seed(args, seed):
    index, repair = 3, False
    for _ in range(5):
        request = job_path(args, seed, index, repair)
        args.job = request.parent.name
        if not request.is_file() or ((index == 4 or repair) and not request.with_name("ready.json").is_file()):
            relay.fetch(args)
        outcome = api.dispatch(args.journal, args.scope, args.route_release, request)
        print(json.dumps(outcome, sort_keys=True), flush=True)
        posted = billing(args, request)
        print(json.dumps(posted, sort_keys=True), flush=True)
        if outcome["status"] != "completed":
            # A posted debit can authorize one recovery in the route-specific ledger.
            outcome = api.dispatch(args.journal, args.scope, args.route_release, request)
            print(json.dumps(outcome, sort_keys=True), flush=True)
            posted = billing(args, request)
            print(json.dumps(posted, sort_keys=True), flush=True)
        if outcome["status"] != "completed":
            return {"seed": seed, "round": index, "status": "UNAVAILABLE_TRANSPORT",
                    "detail": outcome["error"]}
        args.reply = "provider_reply.json"
        relay.publish(args)
        state = advance(args, seed)
        if state["status"] in ("COMPLETE", "SCIENTIFIC_REJECTED", "UNAVAILABLE_TRANSPORT"):
            return state
        if state["status"] == "WAITING_FOR_COMPUTE_LEASE":
            raise RuntimeError("the physical GPU continuation needs a fresh compute window")
        index = state["round"]
        repair = state["status"] == "WAITING_FOR_REPAIR"
    raise RuntimeError(f"Scientific seed {seed} exceeded its two-round request transitions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("outbox", "journal", "scope", "route-release", "identity", "gpu-command"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--remote-outbox", type=PurePosixPath, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--host-key-alias", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--receipts-output", type=Path, required=True)
    args = parser.parse_args()
    args.gpu_command = args.gpu_command.read_text().rstrip()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seed selection must be unique")
    args.receipts_output.mkdir(mode=0o700, parents=True, exist_ok=True)
    statuses = []
    for seed in args.seeds:
        status = run_seed(args, seed)
        statuses.append(status)
        if status["status"] == "COMPLETE":
            for tail in ("contract", "complete"):
                name = f"seed_{seed}_{tail}.json"
                raw = relay.ssh(args, ["cat", str(args.remote_outbox.parent / name)])
                relay.save(args.receipts_output / name, raw)
        name = f"seed_{seed}_status.json"
        relay.save(args.receipts_output / name, (json.dumps(status, sort_keys=True) + "\n").encode())
    print(json.dumps({"summary": statuses}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
