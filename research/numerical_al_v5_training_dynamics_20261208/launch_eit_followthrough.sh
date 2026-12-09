#!/bin/bash
set -euo pipefail
study_path=research/numerical_al_v5_training_dynamics_20261208
COPYFILE_DISABLE=1 tar --no-xattrs -cf - "$study_path"/{gpu_screen.py,selectors.py,fast_trajectory_banks.py,continuation.py,FROZEN_CONFIG.json,CONTINUATION_GATE.json,overnight_eit_worker.sh} |
ssh -p 42030 -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 eit-hpc 'set -eu
base=/1/column_chromatography_prediction
v5="$base/numerical_al_v5_training_dynamics_20261208"
deploy=$(mktemp -d "$v5/source.overnight.XXXXXX")
tar -xf - -C "$deploy"
receipt=$(mktemp -d "$v5/overnight.XXXXXX")
nohup bash "$deploy/research/numerical_al_v5_training_dynamics_20261208/overnight_eit_worker.sh" "$deploy" > "$receipt/worker.log" 2>&1 < /dev/null &
pid=$!
printf "%s\n" "$pid" > "$receipt/worker.pid"
printf "OVERNIGHT_LOG=%s/worker.log\nDEPLOY=%s\nPID=%s\n" "$receipt" "$deploy" "$pid"
ps -p "$pid" -o pid,stat,args'
