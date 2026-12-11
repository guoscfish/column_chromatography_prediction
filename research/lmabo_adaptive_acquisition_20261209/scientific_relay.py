"""Copy sealed Scientific request/reply bytes between the EIT and Mac private outboxes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
from tempfile import NamedTemporaryFile


JOB = re.compile(r"lmabo-n-scientific-(157|887|2357|6101|12203)-r(3|4)(-repair)?")
REPLY_NAMES = ("provider_reply.json", "reconciled_provider_reply.json")
REMOTE_PUBLISH = """
import hashlib,json,os,sys
from pathlib import Path
from tempfile import NamedTemporaryFile

path=Path(sys.argv[1])
data=sys.stdin.buffer.read(2_000_001)
if len(data)>2_000_000:
    raise ValueError('Scientific reply exceeds the relay limit')
reply=json.loads(data)
request=path.with_name('request.json')
if (reply.get('job_id')!=path.parent.name
        or reply.get('request_sha256')!=hashlib.sha256(request.read_bytes()).hexdigest()):
    raise ValueError('reply does not bind the sealed GPFS request')
if path.exists():
    if path.read_bytes()!=data:
        raise ValueError('Scientific relay cannot replace a reply')
else:
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name,path)
        finally:
            Path(f.name).unlink(missing_ok=True)
"""


def ssh(args, command, raw=None):
    invocation = ["ssh", "-i", str(args.identity), "-p", str(args.port),
                  "-o", f"HostKeyAlias={args.host_key_alias}", "-o", "IdentitiesOnly=yes",
                  "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no",
                  "-o", "ConnectTimeout=7", args.server, shlex.join(command)]
    return subprocess.run(invocation, input=raw, capture_output=True, timeout=40, check=True).stdout


def save(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"frozen relay file changed: {path.name}")
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            path.hardlink_to(temporary)
        finally:
            temporary.unlink(missing_ok=True)


def fetch(args):
    root = args.remote_outbox
    found = ssh(args, ["find", str(root), "-mindepth", "2", "-maxdepth", "2", "-type", "f",
                       "-name", "request.json"]).decode().splitlines()
    for item in sorted(found):
        remote = PurePosixPath(item)
        job = remote.parent.name
        if remote.parent.parent != root or not JOB.fullmatch(job):
            raise ValueError("unexpected file in the private EIT Scientific outbox")
        if args.job is not None and args.job != job:
            continue
        local = args.outbox / job
        local.mkdir(mode=0o700, exist_ok=True)
        data = ssh(args, ["cat", str(remote)])
        if json.loads(data).get("job_id") != job:
            raise ValueError("GPFS request and job path differ")
        save(local / "request.json", data)
        if job.endswith(("-r4", "-repair")):
            ready = ssh(args, ["cat", str(remote.with_name("ready.json"))])
            if json.loads(ready)["request_sha256"] != sha256(data).hexdigest():
                raise ValueError("outbox is waiting for a matching host science validation receipt")
            save(local / "ready.json", ready)


def publish(args):
    if args.job is None or not JOB.fullmatch(args.job):
        raise ValueError("publish requires one valid study job")
    name = args.reply
    local = args.outbox / args.job / name
    raw = local.read_bytes()
    if len(raw) > 2_000_000:
        raise ValueError("Scientific reply exceeds the relay limit")
    ssh(args, ["python3", "-c", REMOTE_PUBLISH, str(args.remote_outbox / args.job / name)], raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "publish"))
    parser.add_argument("--outbox", type=Path, required=True)
    parser.add_argument("--remote-outbox", type=PurePosixPath, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--host-key-alias", required=True)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--job")
    parser.add_argument("--reply", choices=REPLY_NAMES, default=REPLY_NAMES[0])
    args = parser.parse_args()
    if args.job is not None and not JOB.fullmatch(args.job):
        parser.error("invalid Scientific job ID")
    {"fetch": fetch, "publish": publish}[args.action](args)


if __name__ == "__main__":
    main()
