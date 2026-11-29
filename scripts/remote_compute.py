#!/usr/bin/env python3
"""Sync an explicit research workload and run it on a persistent SSH host."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]

REMOTE_SYNC = """
import hashlib, json, os, sys
from pathlib import Path

work = Path(sys.argv[1]).resolve()
manifest = json.load(sys.stdin)

def checksum(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def destination(name):
    path = work / name
    if path.is_symlink() or path.resolve() != path:
        raise RuntimeError(f'symlink in destination: {path}')
    return path

if len(sys.argv) == 2:
    changed = []
    for name, expected in manifest['sha256'].items():
        path = destination(name)
        if not path.is_file() or checksum(path) != expected:
            changed.append(name)
    print(json.dumps(changed))
else:
    incoming = Path(sys.argv[2])
    for source in incoming.rglob('*'):
        if source.is_file():
            name = source.relative_to(incoming).as_posix()
            if source.is_symlink() or checksum(source) != manifest['sha256'][name]:
                raise RuntimeError(f'invalid staged input: {name}')
    for name, expected in manifest['sha256'].items():
        source, target = incoming / name, destination(name)
        if not source.is_file() and (not target.is_file() or checksum(target) != expected):
            raise RuntimeError(f'missing staged input: {name}')
    for name in manifest['sha256']:
        source, target = incoming / name, destination(name)
        if source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
    record = incoming / 'inputs.json'
    record.write_text(json.dumps(manifest, indent=2) + '\\n')
    os.replace(record, work / '.remote-compute-inputs.json')
"""

WORKER = """
set -u
job=$1; work=$2; gpu=$3; threads=$4; shift 4
cd "$work" || exit 1
printf '%s\\n' "$$" > "$job/pid"
date '+%Y-%m-%dT%H:%M:%S%z' > "$job/started"
export CUDA_VISIBLE_DEVICES="$gpu"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
"$@"
code=$?
date '+%Y-%m-%dT%H:%M:%S%z' > "$job/finished"
printf '%s\\n' "$code" > "$job/.exit"
mv "$job/.exit" "$job/exit"
exit "$code"
"""

STATUS = """
set -e
run=$1; lines=$2
test -d "$run"
for job in "$run"/seed_*; do
    test -d "$job" || continue
    printf '%s ' "${job##*/}"
    if test -f "$job/exit"; then
        printf 'exit=%s ' "$(cat "$job/exit")"
    elif test -f "$job/pid" && ps -ww -p "$(cat "$job/pid")" -o args= | grep -Fq -- "$job"; then
        printf 'running pid=%s ' "$(cat "$job/pid")"
    elif test ! -f "$job/pid" && test -f "$job/slot_pid" && ps -ww -p "$(cat "$job/slot_pid")" -o args= | grep -Fq -- "$job"; then
        printf 'queued '
    else
        printf 'no active worker or recorded exit '
    fi
    test ! -f "$job/gpu" || printf 'gpu=%s ' "$(cat "$job/gpu")"
    test ! -f "$job/started" || printf 'started=%s ' "$(cat "$job/started")"
    test ! -f "$job/finished" || printf 'finished=%s ' "$(cat "$job/finished")"
    printf '\\n'
    test "$lines" -eq 0 || test ! -f "$job/console.log" || tail -n "$lines" "$job/console.log"
done
"""


def ssh_options(args):
    options = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    if args.port:
        options.extend(["-p", str(args.port)])
    return options


def remote_command(args, command):
    return [*ssh_options(args), "--", args.host, shlex.join(command)]


def ssh(args, command, *, payload=None, capture=False):
    return subprocess.run(remote_command(args, command), input=payload, capture_output=capture,
                          text=True, check=True).stdout


def shell(args, script, *parameters, payload=None, capture=False):
    return ssh(args, ["bash", "-c", "set -euo pipefail\n" + script, "remote-compute", *parameters],
               payload=payload, capture=capture)


def identifier(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise argparse.ArgumentTypeError("expected letters, numbers, dots, underscores or hyphens")
    return value


def nonnegative(value):
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return count


def number_list(value):
    return [nonnegative(item) for item in value.split(",")]


def input_name(name):
    path = PurePosixPath(name)
    if (not re.fullmatch(r"[A-Za-z0-9_.\-/]+", name) or path.is_absolute() or path.as_posix() != name
            or any(part.startswith(".") or part.lower() in {"secrets", "credentials"}
                   or part.lower().startswith(("id_rsa", "id_ed25519", "api_key", "github_token"))
                   for part in path.parts)
            or path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}):
        raise ValueError(f"invalid input path: {name!r}")
    file = ROOT / name
    if file.resolve() != file or not file.is_file():
        raise ValueError(f"input must be a regular file with a real path: {name}")
    return name


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check(args):
    shell(args, '''
hostname
date '+%Y-%m-%dT%H:%M:%S%z'
nvidia-smi -L
"$1" -c 'import sys, torch; print(sys.executable, sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
findmnt -T "$2"
df -h "$2" /dev/shm
test -w "$2"
''', args.base_python, args.remote_root)


def transfer(args, stage, names):
    if not names:
        return
    with tempfile.NamedTemporaryFile(mode="w") as listing:
        listing.write("\n".join(names) + "\n")
        listing.flush()
        has_rsync = ssh(args, ["sh", "-c", "command -v rsync || true"], capture=True).strip()
        if shutil.which("rsync") and has_rsync:
            destination = f"{args.host}:{shlex.quote(stage + '/')}"
            subprocess.run(["rsync", "-e", shlex.join(ssh_options(args)), "-rt",
                            "--files-from", listing.name, "./", destination], cwd=ROOT, check=True)
            return
        flags = ["--no-xattrs", "--disable-copyfile"] if sys.platform == "darwin" else []
        with subprocess.Popen(["tar", *flags, "-cf", "-", "-T", listing.name],
                              cwd=ROOT, stdout=subprocess.PIPE) as archive:
            try:
                subprocess.run(remote_command(args, ["tar", "-xf", "-", "-C", stage]),
                               stdin=archive.stdout, check=True)
            finally:
                archive.stdout.close()
            if archive.wait():
                raise RuntimeError("local tar failed")


def sync(args):
    names = list(args.paths)
    if args.manifest:
        names.extend(line.strip() for line in args.manifest.read_text().splitlines()
                     if line.strip() and not line.lstrip().startswith("#"))
    if args.source:
        names.extend(path.relative_to(ROOT).as_posix() for path in (ROOT / "src").rglob("*.py"))
    if not names:
        raise ValueError("supply file paths, --manifest or --source")
    sha256 = {name: file_hash(ROOT / name) for name in sorted({input_name(name) for name in names})}
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = json.dumps({"git_head": git_head, "sha256": sha256})
    program = [args.base_python, "-c", REMOTE_SYNC, args.worktree]
    changed = json.loads(ssh(args, program, payload=manifest, capture=True))
    if not set(changed) <= sha256.keys():
        raise RuntimeError("unexpected remote sync response")
    stage = shell(args, 'mkdir -p "$1"\nmktemp -d "$1/.incoming.XXXXXXXX"',
                  args.worktree, capture=True).strip()
    if not stage.startswith(f"{args.worktree}/.incoming."):
        raise RuntimeError(f"unexpected remote staging path: {stage!r}")
    try:
        transfer(args, stage, changed)
        ssh(args, [*program, stage], payload=manifest)
    finally:
        ssh(args, ["rm", "-r", "--", stage])
    print(f"Transferred {len(changed)} of {len(sha256)} files to {args.worktree}")


def environment(args):
    requirements = args.requirements.read_text()
    shell(args, '''
envroot=$1; python=$2; wheelhouse=$3; offline=$4; no_deps=$5
mkdir -p "$envroot"
envpython="$envroot/venv/bin/python"
if ! test -x "$envpython"; then
    "$python" -m venv --without-pip --system-site-packages "$envroot/venv"
fi
"$python" -c 'import torch; assert torch.version.cuda; print("torch==" + torch.__version__)' > "$envroot/image-torch.txt"
cat > "$envroot/project-requirements.txt"
if test "$offline" = yes; then
    set -- --no-index --find-links "$wheelhouse"
else
    set --
fi
if test "$no_deps" = yes; then
    set -- "$@" --no-deps
fi
printf '%s\\n' "$@" > "$envroot/install-options.txt"
"$envpython" -m pip --isolated install "$@" -c "$envroot/image-torch.txt" -r "$envroot/project-requirements.txt"
"$envpython" -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); assert "torch==" + torch.__version__ == open(sys.argv[1]).read().strip(); assert torch.cuda.is_available()' "$envroot/image-torch.txt" | tee "$envroot/runtime.txt"
"$envpython" -m pip --isolated freeze --all > "$envroot/pip-freeze.txt"
''', args.environment, args.base_python, f"{args.remote_root}/wheels",
          "yes" if args.offline else "no", "yes" if args.no_deps else "no", payload=requirements)


def launch(args):
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command or not args.threads:
        raise ValueError("pass a Python command after --, and at least one CPU thread per worker")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("use unique seeds")
    if len(args.seeds) > 1 and not any("{seed}" in item for item in command):
        raise ValueError("include {seed} in a multi-seed command")
    python = f"{args.environment}/venv/bin/python"
    run = f"{args.runs}/{args.name}"
    slots = [[] for _ in args.gpus]
    prepare = []
    for index, seed in enumerate(args.seeds):
        slot = index % len(slots)
        gpu = args.gpus[slot]
        job = f"{run}/seed_{seed}"
        output = f"{job}/output"
        argv = [part.replace("{seed}", str(seed)).replace("{output}", output) for part in command]
        worker = [python, "-u", *argv]
        if args.timeout:
            worker = ["timeout", "--kill-after=15", str(args.timeout), *worker]
        prepare.append(shlex.join(["prepare_worker", job, str(gpu), *worker]))
        command_line = shlex.join(["bash", "-c", WORKER, "qgeognn-worker", job, args.worktree,
                                   str(gpu), str(args.threads), *worker])
        slots[slot].append((job, f"{command_line} > {shlex.quote(job + '/console.log')} 2>&1"))
    starts = []
    for slot in filter(None, slots):
        jobs, lines = zip(*slot)
        starts.append(shlex.join(["start_slot", "\n".join(lines), *jobs]))
    shell(args, '''
test -x "$1"
test -f "$2/.remote-compute-inputs.json"
mkdir -p "$3"
mkdir "$4"
cp "$2/.remote-compute-inputs.json" "$4/inputs.json"
prepare_worker() {
    local job=$1 gpu=$2
    shift 2
    mkdir "$job"
    printf '%s\\n' "$gpu" > "$job/gpu"
    printf '%s\\n' "$@" > "$job/argv.txt"
}
start_slot() {
    local sequence=$1
    shift
    nohup bash -c "$sequence" qgeognn-slot > /dev/null 2>&1 < /dev/null &
    local pid=$!
    for job in "$@"; do
        printf '%s\\n' "$pid" > "$job/slot_pid"
        printf '%s slot_pid=%s\\n' "$job" "$pid"
    done
}
''' + "\n".join(prepare + starts), python, args.worktree, args.runs, run)


def status(args):
    shell(args, STATUS, f"{args.runs}/{args.name}", str(args.tail))


def pull(args):
    target = args.into.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir()
    try:
        with tempfile.TemporaryDirectory(dir=target) as incoming:
            command = remote_command(args, ["tar", "-cf", "-", "-C", args.runs, args.name])
            with subprocess.Popen(command, stdout=subprocess.PIPE) as stream:
                try:
                    subprocess.run(["tar", "-xf", "-", "-C", incoming], stdin=stream.stdout, check=True)
                finally:
                    stream.stdout.close()
                if stream.wait():
                    raise RuntimeError("remote tar failed")
            (Path(incoming) / args.name).rename(target / args.name)
    except (OSError, RuntimeError, subprocess.CalledProcessError):
        target.rmdir()
        raise
    print(target / args.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="eit-hpc", help="SSH alias or user@host")
    parser.add_argument("--port", type=int, help="override the port set by the SSH alias")
    parser.add_argument("--remote-root", default="/1/column_chromatography_prediction")
    parser.add_argument("--workspace", default="worktree", type=identifier)
    parser.add_argument("--run-directory", default="benchmarks", type=identifier)
    parser.add_argument("--base-python", default="python3")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("check", help="check SSH and the image's GPU, torch and mount")
    sync_parser = commands.add_parser("sync", help="send content-changed allowlisted files")
    sync_parser.add_argument("--source", action="store_true", help="include Python files under src/")
    sync_parser.add_argument("--manifest", type=Path, help="list exact repository-relative input paths")
    sync_parser.add_argument("paths", nargs="*")
    env_parser = commands.add_parser("env", help="prepare a persistent venv using image torch")
    env_parser.add_argument("--requirements", required=True, type=Path)
    env_parser.add_argument("--offline", action="store_true", help="use only the persistent wheels/ directory")
    env_parser.add_argument("--no-deps", action="store_true", help="install a complete pinned wheel list as supplied")
    launch_parser = commands.add_parser("launch", help="start explicit detached Python jobs")
    launch_parser.add_argument("--name", required=True, type=identifier)
    launch_parser.add_argument("--seeds", required=True, type=number_list)
    launch_parser.add_argument("--gpus", required=True, type=number_list,
                               help="ordered GPU slots with one job at a time each, e.g. 0,1,0,1")
    launch_parser.add_argument("--threads", default=2, type=nonnegative)
    launch_parser.add_argument("--timeout", default=0, type=nonnegative, help="per-job wall-clock limit in seconds")
    launch_parser.add_argument("command", nargs=argparse.REMAINDER)
    status_parser = commands.add_parser("status", help="show worker exits, running state and log tails")
    status_parser.add_argument("name", type=identifier)
    status_parser.add_argument("--tail", default=8, type=nonnegative)
    pull_parser = commands.add_parser("pull", help="copy one run to a new local directory")
    pull_parser.add_argument("name", type=identifier)
    pull_parser.add_argument("--into", required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", args.remote_root) or ".." in PurePosixPath(args.remote_root).parts:
        parser.error("--remote-root must be a simple absolute path")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_\.@-]*", args.host):
        parser.error("--host must be an SSH alias, DNS name or user@host")
    args.remote_root = args.remote_root.rstrip("/")
    args.worktree = f"{args.remote_root}/{args.workspace}"
    args.environment = f"{args.remote_root}/environment"
    args.runs = f"{args.remote_root}/{args.run_directory}"
    actions = {"check": check, "sync": sync, "env": environment,
               "launch": launch, "status": status, "pull": pull}
    try:
        actions[args.action](args)
    except subprocess.CalledProcessError as error:
        if error.stderr:
            print(error.stderr.strip(), file=sys.stderr)
        parser.exit(1, f"{args.action} failed with exit status {error.returncode}\n")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{args.action} failed: {error}\n")


if __name__ == "__main__":
    main()
