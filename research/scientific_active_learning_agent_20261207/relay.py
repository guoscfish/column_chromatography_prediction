"""Transfer one method, seed and round's immutable gateway files over the trusted EIT link."""

import argparse
import base64
import binascii
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import time

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import dumps, once, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.response_schema import parse_response

from .provider_jobs import (
    KEY_SLOT, MAX_ROUNDS, REASONING_EFFORT, SEEDS, SERVED_MODEL, SHA256, WIRE_MODE,
    canonical_bytes, job_identity, load_envelope,
)


HOST = "root@eias-member.eitech.edu.cn"
HOST_ALIAS = "[eias-member.eitech.edu.cn]:42003"
MODULE = "research.scientific_active_learning_agent_20261207.relay"


def _job_scope(name, scope):
    identity = job_identity(name)
    if (identity.method, identity.seed, identity.round) != (scope["method"], scope["seed"], scope["round"]):
        raise ValueError("relayed job lies outside the requested method, seed or round")
    return identity


def _matching(path, scope):
    if not path.is_dir():
        raise ValueError("the selected outbox does not exist")
    result = {}
    for request in sorted(path.glob("*/request.json")):
        name = request.parent.name
        identity = job_identity(name)
        if (identity.method, identity.seed, identity.round) == (scope["method"], scope["seed"], scope["round"]):
            result[name] = request
    return result


def _encode(data):
    return {"sha256": sha256(data).hexdigest(), "bytes_base64": base64.b64encode(data).decode("ascii")}


def _decode(packet):
    if not isinstance(packet, dict) or packet.keys() != {"sha256", "bytes_base64"}:
        raise ValueError("unexpected relay byte envelope")
    try:
        data = base64.b64decode(packet["bytes_base64"], validate=True)
    except (ValueError, TypeError, binascii.Error) as error:
        raise ValueError("invalid relay byte encoding") from error
    value = parse_response(data.decode("utf-8"))
    if (sha256(data).hexdigest() != packet["sha256"] or not isinstance(value, dict)
            or data != canonical_bytes(value)):
        raise ValueError("relayed JSON bytes or immutable serialization changed")
    return value


def _verified_reply(name, request_sha, reply):
    if (reply.get("job_id"), reply.get("request_sha256"), reply.get("key_slot"), reply.get("wire_mode")) != (
        name, request_sha, KEY_SLOT, WIRE_MODE
    ) or reply.get("status") not in ("completed", "stopped"):
        raise ValueError("provider receipt does not bind the request, route or terminal status")
    if reply["status"] == "completed" and (
        reply.get("model") != SERVED_MODEL or not reply.get("response_id")
        or (reply.get("model_identity") or {}).get("reported_reasoning_effort") != REASONING_EFFORT
    ):
        raise ValueError("completed reply does not establish the qualified model identity")


def prepare_local(outbox, journal, scope):
    from .gateway import load_job
    from .recovered_gateway import reply_binding

    outbox.mkdir(parents=True, exist_ok=True)
    requests = _matching(outbox, scope)
    known = {}
    replies = {}
    for name, path in requests.items():
        _, _, request_sha = load_job(path)
        known[name] = request_sha
        saved = journal / "jobs" / name
        terminal = saved / "provider_reply.json"
        if not terminal.is_file():
            continue
        reservation_path = saved / "reservation.json"
        reservation = read(reservation_path) if reservation_path.is_file() else reply_binding(journal, name)
        reply_packet = _encode(terminal.read_bytes())
        reply = _decode(reply_packet)
        _verified_reply(name, request_sha, reply)
        if not reservation or reservation.get("job_id") != name or reservation.get("request_sha256") != request_sha:
            raise ValueError("relayed provider receipt has no exact matching local reservation")
        replies[name] = reply_packet
    return {"scope": scope, "known": known, "replies": replies}


def exchange_remote(outbox, scope, incoming):
    if (not isinstance(incoming, dict) or incoming.keys() != {"scope", "known", "replies"}
            or incoming["scope"] != scope or not isinstance(incoming["known"], dict)
            or not isinstance(incoming["replies"], dict)
            or incoming["replies"].keys() - incoming["known"].keys()):
        raise ValueError("invalid incoming relay scope")
    paths = _matching(outbox, scope)
    known, replies = incoming["known"], incoming["replies"]
    publications = {}
    for name, request_sha in known.items():
        _job_scope(name, scope)
        if not isinstance(request_sha, str) or not SHA256.fullmatch(request_sha) or name not in paths:
            raise ValueError("remote request differs from the exact known local bytes")
    requests = {}
    for name, path in paths.items():
        raw = path.read_bytes()
        packet = _encode(raw)
        if name in known and packet["sha256"] != known[name]:
            raise ValueError("remote request differs from the exact known local bytes")
        load_envelope(name, raw, canonical=True)
        if name not in known:
            requests[name] = packet
        if name in replies:
            reply = _decode(replies[name])
            _verified_reply(name, packet["sha256"], reply)
            publications[path.with_name("provider_reply.json")] = reply
    for location, reply in publications.items():
        once(location, reply)
    return {"scope": scope, "requests": requests, "acknowledged": sorted(replies)}


def accept_local(outbox, sent, received):
    from .gateway import load_job

    scope = sent["scope"]
    if (not isinstance(received, dict) or received.keys() != {"scope", "requests", "acknowledged"}
            or received["scope"] != scope or not isinstance(received["requests"], dict)
            or received["acknowledged"] != sorted(sent["replies"])
            or received["requests"].keys() & sent["known"].keys()):
        raise ValueError("relay acknowledgment does not match the request scope")
    publications = {}
    with TemporaryDirectory(prefix="scientific-al-relay-") as temp:
        for name, packet in received["requests"].items():
            _job_scope(name, scope)
            value = _decode(packet)
            check = Path(temp) / name / "request.json"
            once(check, value)
            _, _, confirmed = load_job(check)
            if confirmed != packet["sha256"]:
                raise ValueError("imported request differs from the exact remote bytes")
            publications[outbox / name / "request.json"] = value
    for path, value in publications.items():
        once(path, value)
    return {"fetched": sorted(received["requests"]), "delivered": received["acknowledged"]}


def _exchange_failure(error):
    if isinstance(error, subprocess.TimeoutExpired):
        return "EIT receipt exchange timed out before acknowledgement"
    if error.returncode == 255:
        return "SSH transport failed before the EIT exchange acknowledged"
    diagnostics = error.stderr or ""
    missing = re.search(r"ModuleNotFoundError: No module named ['\"]([A-Za-z0-9_.]{1,100})['\"]", diagnostics)
    if missing:
        return f"EIT Python module unavailable ({missing[1]}); check the deployed source layers"
    if "ImportError:" in diagnostics:
        return "EIT Python import failed; check the deployed exchange sources and Python path"
    return f"EIT receipt exchange stopped before acknowledgement (exit {error.returncode})"


def ssh_command(port, remote):
    return [
        "/usr/bin/ssh", "-4", "-i", str(Path.home() / ".ssh" / "id_ed25519_eit"),
        "-o", f"HostKeyAlias={HOST_ALIAS}", "-o", "StrictHostKeyChecking=yes", "-o", "BatchMode=yes",
        "-o", "IdentitiesOnly=yes", "-o", "UseKeychain=yes", "-o", "ConnectTimeout=8",
        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-p", str(port), HOST, shlex.join(remote),
    ]


def sync(args, scope):
    sent = prepare_local(args.outbox, args.journal, scope)
    remaining = args.deadline_unix - time()
    if remaining <= 0:
        raise RuntimeError("relay deadline elapsed before connection")
    remote = [
        "env", f"PYTHONPATH={':'.join(args.remote_pythonpath)}", str(args.remote_python), "-m", MODULE,
        "exchange", "--outbox", str(args.remote_outbox), "--method", scope["method"],
        "--seed", str(scope["seed"]), "--round", str(scope["round"]),
    ]
    try:
        result = subprocess.run(ssh_command(args.ssh_port, remote), input=dumps(sent), capture_output=True, text=True,
                                check=True, timeout=min(remaining, 45))
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
        raise RuntimeError(_exchange_failure(error)) from None
    return accept_local(args.outbox, sent, parse_response(result.stdout))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("sync", "exchange"))
    cli.add_argument("--outbox", type=Path, required=True)
    cli.add_argument("--method", choices=MAX_ROUNDS, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--round", type=int, required=True)
    cli.add_argument("--journal", type=Path)
    cli.add_argument("--remote-outbox", type=PurePosixPath)
    cli.add_argument("--remote-python", type=PurePosixPath)
    cli.add_argument("--remote-pythonpath", action="append", default=[])
    cli.add_argument("--ssh-port", type=int, default=42023)
    cli.add_argument("--deadline-unix", type=int)
    args = cli.parse_args()
    scope = {"method": args.method, "seed": args.seed, "round": args.round}
    if not 0 <= args.round < MAX_ROUNDS[args.method]:
        cli.error("round lies outside the registered study budget")
    if args.mode == "exchange":
        print(dumps(exchange_remote(args.outbox, scope, parse_response(sys.stdin.read()))))
        return
    if (not all((args.journal, args.remote_outbox, args.remote_python, args.remote_pythonpath, args.deadline_unix))
            or not args.remote_outbox.is_absolute() or not args.remote_python.is_absolute()
            or not all(PurePosixPath(path).is_absolute() and ":" not in path for path in args.remote_pythonpath)
            or not 1 <= args.ssh_port <= 65535):
        cli.error("sync requires the local journal, absolute EIT paths, verified SSH port and deadline")
    print(dumps(sync(args, scope)))


if __name__ == "__main__":
    main()
