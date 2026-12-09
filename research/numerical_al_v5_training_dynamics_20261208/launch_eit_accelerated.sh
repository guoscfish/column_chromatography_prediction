#!/bin/bash
# Replace only the earlier V5 row-oracle worker, retaining its raw pilot.
set -euo pipefail
study_path=research/numerical_al_v5_training_dynamics_20261208
COPYFILE_DISABLE=1 tar -cf - "$study_path"/{gpu_screen.py,selectors.py,fast_trajectory_banks.py,continuation.py,FROZEN_CONFIG.json,CONTINUATION_GATE.json,test_selectors.py} |
ssh -p 42030 -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 eit-hpc 'set -eu
base=/1/column_chromatography_prediction
v5="$base/numerical_al_v5_training_dynamics_20261208"
prior="$v5/phase1.1iF82M"
deploy=$(mktemp -d "$v5/source.XXXXXX")
tar -xf - -C "$deploy"
study="$base/scientific_active_learning_agent_20261207"
night="$base/llm_numerical_overnight_20261205"
stagewise="$base/llm_numerical_revision_stagewise_20261206/deploy"
v4="$base/numerical_al_v4_method_improvement_20261202"
v3="$base/numerical_al_v3_long_horizon_20261129/releases/bab9c9b2c6429ca3ea7e4ede0707234b4d9eb5fc2786982079885c6d6510b725"
gpu=GPU-0e1e1de5-432b-d649-2272-2e526ce6b2b4
lease="$base/formal_cuda/row4g_b32_20261124/physical_gpu_leases/$gpu"
parity="$study/experiment/hardware/$gpu/hardware_parity.json"
test -f "$prior/seed_157/L333/parity.json"
old_pid=$(cat "$prior/worker.pid")
test "$old_pid" = 14138
old_command=$(ps -p "$old_pid" -o args= || :)
case "$old_command" in
  *"research.numerical_al_v5_training_dynamics_20261208.gpu_screen"*"--output $prior "*)
    kill -TERM "$old_pid"
    ;;
  ""|*"<defunct>"*) ;;
  *) printf "Refusing to signal PID %s because its process identity changed.\n" "$old_pid" >&2; exit 1 ;;
esac
for wait_step in $(seq 1 30); do
  if flock -n "$lease/physical-gpu-1.lock" true && ! nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -Fq "$gpu"; then
    break
  fi
  sleep 1
done
flock -n "$lease/physical-gpu-1.lock" true
if nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -Fq "$gpu"; then exit 1; fi
worker=$(mktemp -d "$v5/phase1.fast.XXXXXX")
next=$(mktemp -d "$v5/continuation.XXXXXX")
export PYTHONPATH="$deploy:$study/migration_42030.etslFn:$study/release.cnY72o:$study/release.HD6mIP:$night/source_task_d_20261206:$stagewise:$v4/source:$v3:$night/source_task_c:$base/worktree"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
deadline=$(( $(date +%s) + 3600 ))
cd "$base/worktree"
set -- --n0 "$study/experiment" --lease-root "$lease" --hardware-parity "$parity" --parity-source "$night/task_d" --gpu 1 --deadline-unix "$deadline"
nohup "$base/environment/venv/bin/python" -u -m research.numerical_al_v5_training_dynamics_20261208.gpu_screen "$@" --output "$worker" --prior-pilot "$prior" --gradient-backend cpu_chunk > "$worker/worker.log" 2>&1 < /dev/null &
pid=$!
printf "%s\n" "$pid" > "$worker/worker.pid"
nohup "$base/environment/venv/bin/python" -u -m research.numerical_al_v5_training_dynamics_20261208.continuation "$@" --phase1 "$worker" --output "$next" --wait-pid "$pid" > "$next/worker.log" 2>&1 < /dev/null &
next_pid=$!
printf "%s\n" "$next_pid" > "$next/worker.pid"
printf "OUTPUT=%s\nCONTINUATION=%s\nDEPLOY=%s\nPID=%s\nCONTINUATION_PID=%s\nDEADLINE=%s\n" "$worker" "$next" "$deploy" "$pid" "$next_pid" "$deadline"
ps -p "$pid,$next_pid" -o pid,stat,args'
