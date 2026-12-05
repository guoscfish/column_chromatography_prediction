#!/usr/bin/env python3
"""List or remove ignored Python caches and Finder metadata in this checkout."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import stat
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIRS = {"__pycache__", ".pytest_cache"}
PATHS = [":(glob)**/.DS_Store", *[f":(glob)**/{name}/**" for name in sorted(CACHE_DIRS)]]


def clean(root: Path, *, older_than_days: int, apply: bool) -> tuple[int, int]:
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--", *PATHS],
        cwd=root,
    )
    cutoff = time.time() - older_than_days * 86400
    count = size = 0
    directories = set()
    for name in filter(None, files.split(b"\0")):
        path = root / os.fsdecode(name)
        if path.resolve() != path:
            continue
        try:
            entry = path.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(entry.st_mode) or entry.st_mtime > cutoff:
            continue
        if apply:
            path.unlink(missing_ok=True)
            for parent in path.parents:
                if parent == root:
                    break
                if any(part in CACHE_DIRS for part in parent.relative_to(root).parts):
                    directories.add(parent)
        else:
            print(path.relative_to(root))
        count += 1
        size += entry.st_size
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        try:
            directory.rmdir()
        except OSError:
            # Other files may remain in the cache or be created by a live process.
            pass
    return count, size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--older-than-days", type=int, default=7)
    parser.add_argument("--apply", action="store_true", help="remove the listed files")
    args = parser.parse_args()
    if args.older_than_days < 0:
        parser.error("--older-than-days must be nonnegative")
    count, size = clean(ROOT, older_than_days=args.older_than_days, apply=args.apply)
    action = "Removed" if args.apply else "Eligible"
    print(f"{action}: {count} files, {size:,} bytes")


if __name__ == "__main__":
    main()
