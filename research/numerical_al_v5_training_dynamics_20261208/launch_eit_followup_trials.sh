#!/bin/bash
set -euo pipefail
study_path=research/numerical_al_v5_training_dynamics_20261208
COPYFILE_DISABLE=1 tar --no-xattrs -cf - "$study_path"/{followup_worker.py,FOLLOWUP_FROZEN_CONFIG.json,scenario_rerank.py,condition_contrast_ivr.py,online_teacher.py,results/prequential/feedback.csv} |
ssh -p 42030 -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 eit-hpc 'set -eu
base=/1/column_chromatography_prediction
v5="$base/numerical_al_v5_training_dynamics_20261208"
deploy=$(mktemp -d "$v5/source.followup.XXXXXX")
tar -xf - -C "$deploy"
study="$base/scientific_active_learning_agent_20261207"
night="$base/llm_numerical_overnight_20261205"
stagewise="$base/llm_numerical_revision_stagewise_20261206/deploy"
v4="$base/numerical_al_v4_method_improvement_20261202"
v3="$base/numerical_al_v3_long_horizon_20261129/releases/bab9c9b2c6429ca3ea7e4ede0707234b4d9eb5fc2786982079885c6d6510b725"
gpu=GPU-0e1e1de5-432b-d649-2272-2e526ce6b2b4
lease="$base/formal_cuda/row4g_b32_20261124/physical_gpu_leases/$gpu"
parity="$study/experiment/hardware/$gpu/hardware_parity.json"
worker=$(mktemp -d "$v5/followup.XXXXXX")
export PYTHONPATH="$deploy:$v5/source.overnight.Zy9gLZ:$study/migration_42030.etslFn:$study/release.cnY72o:$study/release.HD6mIP:$night/source_task_d_20261206:$stagewise:$v4/source:$v3:$night/source_task_c:$base/worktree"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
deadline=$(( $(date +%s) + 2700 ))
cd "$base/worktree"
nohup "$base/environment/venv/bin/python" -u -m research.numerical_al_v5_training_dynamics_20261208.followup_worker \
  --n0 "$study/experiment" --output "$worker" --lease-root "$lease" --hardware-parity "$parity" --parity-source "$night/task_d" --gpu 1 \
  --deadline-unix "$deadline" --feedback "$deploy/research/numerical_al_v5_training_dynamics_20261208/results/prequential/feedback.csv" > "$worker/worker.log" 2>&1 < /dev/null &
pid=$!
printf "%s\n" "$pid" > "$worker/worker.pid"
printf "OUTPUT=%s\nDEPLOY=%s\nPID=%s\nDEADLINE=%s\n" "$worker" "$deploy" "$pid" "$deadline"
ps -p "$pid" -o pid,ppid,stat,args'
