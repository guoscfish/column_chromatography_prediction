#!/bin/bash
# Server-side follow-through for the originally allocated GPU 1.
set -eu
deploy=$1
base=/1/column_chromatography_prediction
v5="$base/numerical_al_v5_training_dynamics_20261208"
phase1="$v5/phase1.fast.DaCCU6"
previous_cont="$v5/continuation.E2xJmY"
study="$base/scientific_active_learning_agent_20261207"
night="$base/llm_numerical_overnight_20261205"
stagewise="$base/llm_numerical_revision_stagewise_20261206/deploy"
v4="$base/numerical_al_v4_method_improvement_20261202"
v3="$base/numerical_al_v3_long_horizon_20261129/releases/bab9c9b2c6429ca3ea7e4ede0707234b4d9eb5fc2786982079885c6d6510b725"
gpu=GPU-0e1e1de5-432b-d649-2272-2e526ce6b2b4
lease="$base/formal_cuda/row4g_b32_20261124/physical_gpu_leases/$gpu"
parity="$study/experiment/hardware/$gpu/hardware_parity.json"
export PYTHONPATH="$deploy:$study/migration_42030.etslFn:$study/release.cnY72o:$study/release.HD6mIP:$night/source_task_d_20261206:$stagewise:$v4/source:$v3:$night/source_task_c:$base/worktree"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
stop_at=$(date -d '2026-12-09 06:00:00 +0800' +%s)
cd "$base/worktree"
python="$base/environment/venv/bin/python"
wait_for() {
  local pid="$1" state
  while [ "$(date +%s)" -lt "$((stop_at - 240))" ]; do
    state=$(ps -p "$pid" -o stat= || :)
    case "$state" in ""|Z*) return ;; esac
    sleep 20
  done
}
printf 'FOLLOW_THROUGH waiting for original V5 phase1, final operating cutoff %s\n' "$stop_at"
wait_for "$(cat "$phase1/worker.pid")"
wait_for "$(cat "$previous_cont/worker.pid")"
if [ "$(date +%s)" -ge "$((stop_at - 240))" ]; then exit 0; fi
complete_count=$(find "$phase1" -mindepth 3 -maxdepth 3 -name complete.json | wc -l)
if [ "$complete_count" -lt 10 ]; then
  if ! grep -Fq 'TimeoutError: Approaching registered lease deadline' "$phase1/worker.log"; then
    printf 'HOLD unexpected first worker termination with %s completed origins\n' "$complete_count"
    exit 0
  fi
  set -- --n0 "$study/experiment" --lease-root "$lease" --hardware-parity "$parity" --parity-source "$night/task_d" --gpu 1 --deadline-unix "$stop_at"
  printf 'RESUME_PHASE1 after normal 60-minute cutoff with %s origins completed\n' "$complete_count"
  "$python" -u -m research.numerical_al_v5_training_dynamics_20261208.gpu_screen "$@" --output "$phase1" \
    --prior-pilot "$v5/phase1.1iF82M" --resume --gradient-backend cpu_chunk --dual-best-projection
else
  set -- --n0 "$study/experiment" --lease-root "$lease" --hardware-parity "$parity" --parity-source "$night/task_d" --gpu 1 --deadline-unix "$stop_at"
fi
if [ -f "$previous_cont/phase3_decision.json" ]; then
  printf 'FOLLOW_THROUGH original continuation made a Phase 3 decision\n'
  exit 0
fi
next=$(mktemp -d "$v5/continuation.overnight.XXXXXX")
printf 'CONTINUATION_PATH=%s\n' "$next"
"$python" -u -m research.numerical_al_v5_training_dynamics_20261208.continuation "$@" --phase1 "$phase1" --output "$next"
