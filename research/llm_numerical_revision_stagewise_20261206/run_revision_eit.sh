#!/usr/bin/env bash
set -euo pipefail

gpfs=${1:?GPFS project root}
deployment=${2:?new study source deployment}
task_d_deployment=${3:?qualified Task D source and data deployment}
deadline=${4:?safe cutoff as Unix seconds}
shift 4

night="$gpfs/llm_numerical_overnight_20261205"
output="$gpfs/llm_numerical_revision_stagewise_20261206/b"
formal="$gpfs/formal_cuda/row4g_b32_20261124"
v3="$gpfs/numerical_al_v3_long_horizon_20261129/releases/bab9c9b2c6429ca3ea7e4ede0707234b4d9eb5fc2786982079885c6d6510b725"
v4="$gpfs/numerical_al_v4_method_improvement_20261202/source"
stage_a="$gpfs/numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card"
uuid=GPU-a610f2f9-1387-88fd-7e51-e701958157aa
lease="$formal/physical_gpu_leases/$uuid"
python="$gpfs/environment/venv/bin/python"

test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 0)" = "$uuid"
test -f "$lease/physical-gpu-0.lock"
mkdir -p "$output"
export PYTHONPATH="$deployment:$task_d_deployment:$v4:$v3:$night/source_task_c:$gpfs/worktree"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$gpfs/worktree"

while ! flock -n "$lease/physical-gpu-0.lock" true; do
    if (( $(date +%s) + 150 >= deadline )); then exit 0; fi
    sleep 3
done
exec "$python" -u -m research.llm_numerical_revision_stagewise_20261206.run_b \
    --output "$output" --source "$night/task_d" --data-root "$task_d_deployment" \
    --anchor-root "$formal/trajectories" --stage-a "$stage_a" --lease-root "$lease" \
    --gpu 0 --deadline "$deadline" "$@"
