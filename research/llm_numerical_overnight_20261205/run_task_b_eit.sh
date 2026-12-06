#!/usr/bin/env bash
set -euo pipefail

base=${1:?GPFS project root}
gpu=${2:?physical GPU index}
uuid=${3:?physical GPU UUID}
target=${4:?synchronized target budget}
overnight="$base/llm_numerical_overnight_20261205"
deploy="$overnight/task_b_deploy_20261206"
out="$overnight/task_b"
lease="$base/formal_cuda/row4g_b32_20261124/physical_gpu_leases/$uuid"
v4="$base/numerical_al_v4_method_improvement_20261202/source"
v3="$base/numerical_al_v3_long_horizon_20261129/releases/bab9c9b2c6429ca3ea7e4ede0707234b4d9eb5fc2786982079885c6d6510b725"
python="$base/environment/venv/bin/python"
entry=${5:-task_b}
case "$entry" in
    task_b|resume_task_b) ;;
    *) printf 'Unknown Task B entry point: %s\n' "$entry" >&2; exit 1 ;;
esac

actual=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$gpu")
if [[ "$actual" != "$uuid" ]]; then
    printf 'GPU index %s resolved to %s, expected %s\n' "$gpu" "$actual" "$uuid" >&2
    exit 1
fi
mkdir -p "$lease" "$out"
if [[ ! -e "$lease/physical-gpu-$gpu.lock" ]]; then
    (set -o noclobber; : > "$lease/physical-gpu-$gpu.lock")
fi
export PYTHONPATH="$deploy:$v4:$v3:$base/worktree"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$base/worktree"
exec "$python" -m "research.llm_numerical_overnight_20261205.$entry" \
    --gpu "$gpu" --lease-root "$lease" --inputs "$deploy/llm-numerical-task-b-inputs-20261206" \
    --output "$out" --target "$target" --allow-bridge
