"""Verify historical outbound System messages from their raw, local archives."""

import argparse
from collections import Counter
import csv
from difflib import unified_diff
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "research/purellm_protocol_value_audit_20261205"
NEW_COMMIT = "61a5da334eeebca4c5e112c3b06321f558894a6c"
NEW_ARCHIVE = (
    "reports/purellm_a7_baseline_rerun_20261202/"
    "astra_xhigh_l493/requests_and_replies.jsonl.gz"
)
LEGACY = "15c3cb96ad70ee0f6be8ed1bb964400e138dd4a3ab3d78ef650c1e5b12293362"
CURRENT = "aa9e1941362be7b47dd5ea847379e51f36ae5729932a3f20b75501be7a231c04"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def payload_sha256(payload):
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True,
                           allow_nan=False, separators=(",", ":"))
    return sha256(canonical.encode()).hexdigest()


def system_message(payload):
    messages = [entry["content"] for entry in payload["input"] if entry["role"] == "system"]
    require(len(messages) == 1 and isinstance(messages[0], str), "invalid System message count or shape")
    return messages[0]


def recover(spool):
    with (AUDIT / "protocol_attempts.csv").open(newline="") as file:
        index = list(csv.DictReader(file))

    systems = {}
    counts = Counter()
    indexed_new = Counter()
    for row in index:
        dispatched = row["dispatched"] == "True"
        key = row["system_sha256"]
        counts[row["run"], key, dispatched] += 1
        if row["run"] == "new":
            indexed_new[row["payload_sha256"], key, row["source_sha256"]] += 1
            continue
        raw = (spool / row["source"]).read_bytes()
        require(sha256(raw).hexdigest() == row["source_sha256"], "old job SHA-256 mismatch")
        request = json.loads(raw)["request"]
        require(payload_sha256(request["payload"]) == request["payload_sha256"]
                == row["payload_sha256"], "old payload SHA-256 mismatch")
        system = system_message(request["payload"])
        require(sha256(system.encode()).hexdigest() == key, "old System SHA-256 mismatch")
        if dispatched:
            systems["old_" + key] = system

    raw = subprocess.check_output(["git", "show", f"{NEW_COMMIT}:{NEW_ARCHIVE}"], cwd=ROOT)
    archive_new = Counter()
    for line in gzip.decompress(raw).splitlines():
        entry = json.loads(line)
        payload = entry["payload"]
        payload_hash = payload_sha256(payload)
        require(payload_hash == entry["payload_sha256"], "new payload SHA-256 mismatch")
        system = system_message(payload)
        key = sha256(system.encode()).hexdigest()
        systems["new_" + key] = system
        archive_new[payload_hash, key, entry["raw_response_sha256"]] += 1
    require(indexed_new == archive_new, "new attempt index differs from the request archive")
    require(systems == json.loads((AUDIT / "protocol_system_messages.json").read_text()),
            "raw outbound System messages differ from the published audit")
    return systems, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spool", type=Path, default=Path.home() / ".config" / "purellm")
    parser.add_argument("--format", choices=("summary", "system-json", "diff"), default="summary")
    args = parser.parse_args()
    systems, counts = recover(args.spool)
    if args.format == "system-json":
        print(json.dumps(systems, ensure_ascii=False, indent=2))
    elif args.format == "diff":
        primary = "old_" + LEGACY
        current = "new_" + CURRENT
        comparisons = [(primary, current)] + [(primary, key) for key in sorted(systems)
                                               if key.startswith("old_") and key != primary]
        for first, second in comparisons:
            for line in unified_diff(systems[first].splitlines(), systems[second].splitlines(),
                                     fromfile=first, tofile=second, lineterm=""):
                print(line)
    else:
        for name in sorted(systems):
            arm, key = name.split("_", 1)
            dispatched = counts[arm, key, True]
            not_dispatched = counts[arm, key, False]
            print(f"{arm} {key} characters={len(systems[name])} "
                  f"dispatched={dispatched} undispatched={not_dispatched}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
