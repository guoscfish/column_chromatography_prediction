#!/usr/bin/env python3
"""Remove or restore local Free-CW transport sidecars backed by Git."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import errno
import gzip
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
SELECTIONS = "studies/active_learning/free_cw_sol61_xhigh_five_to1485_20261101/selections"
PUBLICATION = "reports/free_cw_final_20261112"
SEEDS = (157, 887, 2357, 6101, 12203)
SIDECAR = re.compile(
    rf"{re.escape(SELECTIONS)}/seed_(?:{'|'.join(map(str, SEEDS))})/free_cw_sol61_xhigh_rerun32/"
    r"round_(?:[012]\d|3[0-5])/(?:attempt_\d+_\d+(?:\.started)?|stream_\d+_\d+)\.json"
)
DIRECTORY_FLAGS = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def published_receipts(head: str):
    manifest = json.loads(git("show", f"{head}:{PUBLICATION}/publication_manifest.json"))
    snapshot = manifest["snapshot"]
    if snapshot["status"] != "FINAL_180_BATCHES_COMPLETE" or snapshot["completed_fits"] != 180:
        raise ValueError("The Free-CW publication does not attest to a complete run.")
    archives = {}
    for seed in SEEDS:
        key = f"receipts/seed_{seed}_receipts.jsonl.gz"
        raw = git("show", f"{head}:{PUBLICATION}/{key}")
        info = manifest["lossless_archives"][key]
        if len(raw) != info["archive_bytes"] or hashlib.sha256(raw).hexdigest() != info["sha256"]:
            raise ValueError(f"Git receipt archive failed its publication checksum: {key}")
        archives[key] = raw
    return archives


def sidecar_records(raw: bytes):
    with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8") as archive:
        for line in archive:
            record = json.loads(line)
            if SIDECAR.fullmatch(record["path"]):
                yield record


@contextmanager
def open_directory(relative: str, *, create: bool = False):
    """Resolve a repository directory without following any symlink."""
    fd = os.open(ROOT, DIRECTORY_FLAGS)
    try:
        try:
            for part in relative.split("/"):
                try:
                    child = os.open(part, DIRECTORY_FLAGS, dir_fd=fd)
                except FileNotFoundError:
                    if not create:
                        raise
                    try:
                        os.mkdir(part, dir_fd=fd)
                    except FileExistsError:
                        pass
                    child = os.open(part, DIRECTORY_FLAGS, dir_fd=fd)
                os.close(fd)
                fd = child
        except OSError as error:
            if error.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                raise
            yield None
        else:
            yield fd
    finally:
        os.close(fd)


def signature(file_stat):
    return (file_stat.st_dev, file_stat.st_ino, file_stat.st_size,
            file_stat.st_mtime_ns, file_stat.st_ctime_ns)


def original_bytes(record: dict) -> bytes:
    body = record["raw_utf8"].encode("utf-8")
    if hashlib.sha256(body).hexdigest() != record["sha256"]:
        raise ValueError(f"Embedded receipt failed its checksum: {record['path']}")
    return body


def examine(directory: int, name: str, record: dict, cutoff: float, apply: bool, counts: Counter):
    body = original_bytes(record)
    try:
        before = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if not stat.S_ISREG(before.st_mode):
            counts["skipped_non_regular"] += 1
            return
        if before.st_mtime > cutoff:
            counts["skipped_new"] += 1
            return
        if before.st_size != len(body):
            counts["skipped_different"] += 1
            return
        with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                               dir_fd=directory), "rb") as handle:
            if signature(before) != signature(os.fstat(handle.fileno())):
                counts["skipped_changed_during_scan"] += 1
                return
            if handle.read(len(body) + 1) != body:
                counts["skipped_different"] += 1
                return
        if signature(before) != signature(os.stat(name, dir_fd=directory, follow_symlinks=False)):
            counts["skipped_changed_during_scan"] += 1
            return
        if apply:
            os.unlink(name, dir_fd=directory)
        counts["files"] += 1
        counts["bytes"] += len(body)
        counts["allocated_bytes"] += before.st_blocks * 512
    except OSError as error:
        if error.errno not in (errno.ENOENT, errno.ELOOP):
            raise
        counts["skipped_changed_during_scan"] += 1


def restore(directory: int, name: str, record: dict, counts: Counter):
    try:
        os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        counts["skipped_existing"] += 1
        return
    body = original_bytes(record)
    temporary = f".restore-free-cw-{secrets.token_hex(8)}"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                 0o600, dir_fd=directory)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(body)
        # A complete file becomes visible in one operation and cannot replace an existing name.
        try:
            os.link(temporary, name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
        except FileExistsError:
            counts["skipped_existing"] += 1
            return
        counts["files"] += 1
        counts["bytes"] += len(body)
    finally:
        os.unlink(temporary, dir_fd=directory)


def selection_files(*args: str) -> set[str]:
    raw = git("ls-files", "-z", *args, "--", SELECTIONS)
    return {os.fsdecode(name) for name in raw.split(b"\0") if SIDECAR.fullmatch(os.fsdecode(name))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="remove eligible duplicates")
    mode.add_argument("--restore", action="store_true", help="restore missing sidecars using the Git archive")
    parser.add_argument("--min-age-days", type=int, default=7, help="keep files newer than this age")
    args = parser.parse_args()
    if args.min_age_days < 0:
        parser.error("--min-age-days must be nonnegative")
    cutoff = time.time() - args.min_age_days * 86400
    head = git("rev-parse", "HEAD").decode().strip()
    index = Path(os.fsdecode(git("rev-parse", "--git-path", "index").rstrip(b"\n")))
    index = ROOT / index
    index_before = signature(index.stat())
    candidates = set() if args.restore else selection_files("--others", "--ignored", "--exclude-standard")
    tracked = selection_files("--cached") if args.restore else set()
    counts = Counter(files=0, bytes=0)
    if not args.restore:
        counts.update(local_ignored_sidecars=len(candidates), allocated_bytes=0)
    if candidates or args.restore:
        archives = published_receipts(head)
        for raw in archives.values():
            by_directory = itertools.groupby(sidecar_records(raw), key=lambda r: r["path"].rsplit("/", 1)[0])
            for folder, records in by_directory:
                if signature(index.stat()) != index_before:
                    raise RuntimeError("The Git index changed during cleanup. Run again for a fresh scan.")
                with open_directory(folder, create=args.restore) as fd:
                    if fd is None:
                        counts["skipped_unsafe_or_missing_directories"] += 1
                        continue
                    for record in records:
                        path = record["path"]
                        name = path.rsplit("/", 1)[1]
                        if args.restore:
                            if path in tracked:
                                counts["skipped_tracked"] += 1
                            else:
                                restore(fd, name, record, counts)
                        elif path in candidates:
                            candidates.remove(path)
                            examine(fd, name, record, cutoff, args.apply, counts)
    if not args.restore:
        counts["skipped_without_archive_match"] = len(candidates)
    mode_name = "restored" if args.restore else "applied" if args.apply else "dry_run"
    print(json.dumps({"mode": mode_name, "source_commit": head,
                      "min_age_days": args.min_age_days, **counts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
