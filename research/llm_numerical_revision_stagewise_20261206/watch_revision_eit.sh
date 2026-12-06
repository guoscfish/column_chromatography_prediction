#!/usr/bin/env bash
set -euo pipefail

gpfs=${1:?GPFS project root}
deployment=${2:?new study source deployment}
task_d_deployment=${3:?qualified Task D source and data deployment}
deadline=${4:?safe cutoff as Unix seconds}
script="$deployment/research/llm_numerical_revision_stagewise_20261206/run_revision_eit.sh"
output="$gpfs/llm_numerical_revision_stagewise_20261206/b"
seeds=(157 887 2357 6101 12203)

mkdir -p "$output"
exec 9>"$output/.watch.lock"
flock -n 9

staged() {
    local arm seed
    for seed in "${seeds[@]}"; do
        for arm in E F; do
            if [[ ! -f "$output/outbox/b-formal-$arm-$seed-r0/request.json" ]]; then return 1; fi
        done
    done
}

reply_available() {
    local directory=$1
    python3 - "$directory" <<'PY'
import json
from pathlib import Path
import sys

directory = Path(sys.argv[1])
reply = directory / "reconciled_provider_reply.json"
if not reply.is_file():
    reply = directory / "provider_reply.json"
if not reply.is_file():
    sys.exit(1)
record = json.loads(reply.read_bytes())
identity = (record.get("status"), record.get("model"), record.get("key_slot"), record.get("wire_mode"))
sys.exit(0 if identity in {
    ("completed", "gpt-6.2-astra", "key_01", "responses_stream"),
    ("completed", "gpt-6.2-astra@effort:xhigh", "key_01", "responses_stream"),
} and record.get("response_id") else 1)
PY
}

ready() {
    local arm=$1 seed=$2 root directory
    root="$output/seeds/$seed"
    if [[ -f "$root/${arm}_L365.json" ]]; then return 1; fi
    if [[ $arm == D || -f "$root/${arm}_decision.json" ]]; then return 0; fi
    directory="$output/outbox/b-formal-$arm-$seed-r0"
    if [[ -f "$directory-repair/request.json" ]]; then
        [[ ! -f "$directory-repair/validation_failure.json" ]] && reply_available "$directory-repair"
    else
        reply_available "$directory"
    fi
}

while (( $(date +%s) + 150 < deadline )); do
    if ! staged; then
        sleep 10
        continue
    fi
    pending=0
    attempted=0
    for seed in "${seeds[@]}"; do
        selected=()
        for arm in E F D; do
            if [[ ! -f "$output/seeds/$seed/${arm}_L365.json" ]]; then pending=1; fi
            if ready "$arm" "$seed"; then selected+=("$arm"); fi
        done
        if (( ${#selected[@]} )); then
            attempted=1
            log=$(mktemp "$output/watch-node-$seed.XXXXXX.log")
            if bash "$script" "$gpfs" "$deployment" "$task_d_deployment" "$deadline" \
                --seeds "$seed" --arms "${selected[@]}" >"$log" 2>&1; then
                grep -E 'L365 SEALED|WAITING_FOR_REPLY|STOPPED|FAILED|PAUSED' "$log" || true
            elif grep -Fq 'BlockingIOError: [Errno 11]' "$log"; then
                # The A and B workers may race between checking and taking the same physical lock.
                sleep 5
            else
                cat "$log" >&2
                exit 1
            fi
        fi
    done
    if (( ! pending )); then
        printf 'All requested B L365 results sealed.\n'
        exit 0
    fi
    if (( ! attempted )); then sleep 15; fi
done
printf 'B watcher reached the safe checkpoint cutoff.\n'
