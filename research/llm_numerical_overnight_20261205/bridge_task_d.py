"""Relay Task D request and response receipts across SSH without copying credentials."""

import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import file_digest, once, read


JOB_ID = re.compile(r"d-formal-(?:shared|B|C)-(?:157|887|2357|6101|12203)-r[012](?:-repair)?\Z")
GPFS = Path("/1/column_chromatography_prediction")
NIGHT = GPFS / "llm_numerical_overnight_20261205"
DEPLOY = NIGHT / "source_task_d_20261206"
MODULE = "research.llm_numerical_overnight_20261205.bridge_task_d"
SSH = ["/usr/bin/ssh", "-4", "-i", "/Users/fish/.ssh/id_ed25519_eit", "-o",
       "HostKeyAlias=[eias-member.eitech.edu.cn]:42003", "-o", "BatchMode=yes", "-o",
       "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10"]
EIT_HOST = "root@eias-member.eitech.edu.cn"


def _exchange(outbox, supplied):
    known = set(supplied["known"])
    for name, reply in supplied["replies"].items():
        if not JOB_ID.fullmatch(name):
            raise ValueError("unrecognized formal job in relayed response")
        request = outbox / name / "request.json"
        if not request.is_file() or reply["request_sha256"] != file_digest(request) or reply["job_id"] != name:
            raise ValueError("relayed provider receipt differs from the staged request")
        once(request.with_name("provider_reply.json"), reply)
    requests = {p.parent.name: read(p) for p in sorted(outbox.glob("*/request.json"))
                if JOB_ID.fullmatch(p.parent.name) and p.parent.name not in known}
    status_path = outbox.parent / "status.json"
    return {"requests": requests, "received": list(supplied["replies"]),
            "status": read(status_path) if status_path.is_file() else None}


def _mac(runtime, deadline, ssh_port):
    outbox = runtime / "formal_outbox"
    amendment = runtime / "amended_authorization.json"
    authorization = amendment if amendment.exists() else runtime / "authorization.json"
    qualification = read(runtime / "qualification_release.json")
    if not qualification.get("key_slot"):
        raise RuntimeError("formal dispatch requires the same route slot as the qualification")
    dispatch_command = [sys.executable, "-u", "-m",
        "research.llm_numerical_overnight_20261205.gateway_dispatch", "--outbox", str(outbox),
        "--journal", str(runtime / "gateway_journal"), "--authorization", str(authorization),
        "--wire-mode", qualification["wire_mode"], "--key-slot", qualification["key_slot"],
        "--watch", "--deadline-unix", str(deadline)]
    dispatcher = subprocess.Popen(dispatch_command)
    acknowledged = set()
    remote_python = GPFS / "environment/venv/bin/python"
    remote_command = f"PYTHONPATH={shlex.quote(str(DEPLOY))} {shlex.join([str(remote_python), '-m', MODULE, 'exchange'])}"
    connection = [*SSH, "-p", str(ssh_port), EIT_HOST]
    try:
        while True:
            jobs = {request.parent.name: request.parent for request in outbox.glob("*/request.json")
                    if JOB_ID.fullmatch(request.parent.name)}
            replies = {}
            for name, directory in jobs.items():
                response = directory / "provider_reply.json"
                if response.is_file() and name not in acknowledged:
                    replies[name] = read(response)
            try:
                result = subprocess.run([*connection, remote_command],
                    input=json.dumps({"known": sorted(jobs), "replies": replies}), text=True,
                    capture_output=True, timeout=45, check=True)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                print(f"Task D receipt relay waiting: {type(error).__name__}", flush=True)
                if dispatcher.poll() is not None:
                    return dispatcher.returncode
                time.sleep(15)
                continue
            received = json.loads(result.stdout)
            for name, request in received["requests"].items():
                if not JOB_ID.fullmatch(name) or request["job_id"] != name:
                    raise ValueError("unrecognized staged job")
                once(outbox / name / "request.json", request)
            acknowledged.update(received["received"])
            if received["status"] and received["status"]["status"] == "COMPLETE":
                dispatcher.terminate()
                dispatcher.wait()
                return 0
            if dispatcher.poll() is not None:
                return dispatcher.returncode
            time.sleep(15)
    finally:
        if dispatcher.poll() is None:
            dispatcher.terminate()
            dispatcher.wait(timeout=25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("exchange")
    mac = subcommands.add_parser("mac")
    mac.add_argument("--runtime", type=Path, required=True)
    mac.add_argument("--deadline-unix", type=int, required=True)
    mac.add_argument("--ssh-port", type=int, default=42086)
    args = parser.parse_args()
    if args.command == "exchange":
        print(json.dumps(_exchange(NIGHT / "task_d/outbox", json.load(sys.stdin)), ensure_ascii=True,
                         allow_nan=False, separators=(",", ":")))
    else:
        if not 1 <= args.ssh_port <= 65535:
            parser.error("--ssh-port must be between 1 and 65535")
        sys.exit(_mac(args.runtime, args.deadline_unix, args.ssh_port))


if __name__ == "__main__":
    main()
