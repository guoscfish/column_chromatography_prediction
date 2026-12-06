#!/usr/bin/env bash
set -euo pipefail

base=${1:?GPFS project root}
gpu=${2:?physical GPU index}
uuid=${3:?physical GPU UUID}
cutoff=${4:?preservation cutoff with timezone}
export TASK_B_CUTOFF_EPOCH
TASK_B_CUTOFF_EPOCH=$(date -d "$cutoff" +%s)
study="$base/llm_numerical_overnight_20261205"
code="$study/task_b_deploy_20261206/research/llm_numerical_overnight_20261205"
run="$study/task_b"

exec 9>"$run/.continuation_scheduler.lock"
flock -n 9
snapshot() {
    local target=$1
    python3 - "$run" "$target" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
target = int(sys.argv[2])
round_index = (target - 333) // 32
status = json.loads((root / "status.json").read_text())
contract = json.loads((root / "contract.json").read_text())
routes = [f"{method}-{seed}" for seed in contract["seed_order"] for method in contract["arm_order"]]
sealed = sum((root / "rounds" / route / f"round_{round_index:02d}" / "fit_receipt.json").is_file()
             for route in routes)
try:
    command = Path(f"/proc/{status['pid']}/cmdline").read_bytes()
except FileNotFoundError:
    command = b""
if b"research.llm_numerical_overnight_20261205." in command:
    raise SystemExit(f"Task B worker PID {status['pid']} is already active")
print(sealed)
PY
}

if [[ $(snapshot 621) != 20 ]]; then
    printf 'Task B continuation starts after all 20 L621 fits are sealed\n' >&2
    exit 1
fi

finish() {
    local result=$?
    trap - EXIT
    bash "$code/report_task_b_eit.sh" "$base" latest 9>&- || true
    exit "$result"
}
trap finish EXIT

bash "$code/report_task_b_eit.sh" "$base" 621 9>&- &
for target in 653 685 717 749 781 813; do
    if [[ $(snapshot "$target") == 20 ]]; then
        continue
    fi
    remaining=$((TASK_B_CUTOFF_EPOCH - $(date +%s)))
    if ((remaining < 480)); then
        printf '%s Remaining %.0f seconds. Retained last fully sealed Task B node.\n' "$(date -Is)" "$remaining"
        break
    fi
    printf '%s Starting synchronized L%s with %s seconds until preservation cutoff\n' \
        "$(date -Is)" "$target" "$remaining"
    bash "$code/run_task_b_eit.sh" "$base" "$gpu" "$uuid" "$target" resume_task_b
    if [[ $(snapshot "$target") != 20 ]]; then
        printf '%s Preserved partial L%s; no later node started\n' "$(date -Is)" "$target"
        break
    fi
    bash "$code/report_task_b_eit.sh" "$base" "$target" 9>&- &
done
