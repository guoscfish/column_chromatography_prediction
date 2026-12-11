#!/usr/bin/env bash
set -euo pipefail

base=${1:?EIAS project root}
worker=${2:?original residual worker PID}
queue_parent=${3:?original residual queue PID}
card="$base/numerical_al_v5_comprehensive_20261209/card_42058"
formal="$base/formal_cuda/row4g_b32_20261124"
uuid=GPU-5f7ff664-939c-b7c4-c3a7-21ffd14ac07f
python="$base/environment/venv/bin/python"
module=studies.active_learning.numerical_al_v5_comprehensive_20261209.resume_residual_subset
parent_sha=$(sha256sum "$card/residual/trajectory_contract.json" | awk '{print $1}')
args=(--parent-contract-sha256 "$parent_sha" --seeds 157 887 2357
    --output "$card/residual" --diagnostics "$card/crossfit"
    --v3 "$base/numerical_al_v3_long_horizon_20261129/trajectories_a100"
    --stage-a "$base/numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card"
    --anchor-root "$formal/trajectories" --lease-file "$formal/physical_gpu_leases/$uuid/physical-gpu-0.lock"
    --hardware-parity "$base/numerical_al_v5_comprehensive_20261209/hardware/$uuid/hardware_parity.json"
    --parity-source "$base/llm_numerical_overnight_20261205/task_d" --gpu 0)

exec 8>"$card/residual_rebalance.lock"
flock -n 8
cd "$base/worktree"
"$python" -m "$module" --preflight-only "${args[@]}"
printf '%s residual subset preflight passed\n' "$(date -Is)"

# The old worker logs only after step() has sealed the next round. Its next
# round may have begun by the time the signal arrives; native restore handles
# an interrupted attempt and validates all sealed receipts before continuing.
"$python" - "$worker" "$queue_parent" "$card/residual_queue.log" <<'PY'
from pathlib import Path
import os
import re
import signal
import sys
import time

pid, parent = map(int, sys.argv[1:3])
proc = Path(f"/proc/{pid}")

def process_stat():
    try:
        stat = (proc / "stat").read_text().rsplit(")", 1)[-1].split()
    except FileNotFoundError:
        return None
    if stat[0] in {"Z", "X"}:
        return None
    return stat

def identity():
    stat = process_stat()
    if stat is None:
        return None
    try:
        cmd = (proc / "cmdline").read_bytes()
    except FileNotFoundError:
        return None
    if not cmd and process_stat() is None:
        return None
    if int(stat[1]) != parent or b".run_residual\0--task\0trajectory\0" not in cmd:
        raise RuntimeError("Original residual worker PID does not match its queue")
    return stat[19]

stamp = identity()
if stamp is not None:
    with open(sys.argv[3], encoding="utf-8") as log:
        log.seek(0, os.SEEK_END)
        while identity() == stamp:
            line = log.readline()
            if not line:
                time.sleep(0.25)
            elif re.fullmatch(r"V5 R[0-3]/\d+ L\d+ sealed\n", line):
                if identity() == stamp:
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    print(f"Old residual worker released after {line.strip()}", flush=True)
                break
    while (stat := process_stat()) is not None and stat[19] == stamp:
        time.sleep(0.25)
PY

"$python" -u -m "$module" "${args[@]}"
