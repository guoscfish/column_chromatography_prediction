#!/usr/bin/env bash
set -euo pipefail

gpfs=/1/column_chromatography_prediction
night="$gpfs/llm_numerical_overnight_20261205"
historical_uuid=GPU-96f867df-160e-9c31-0c4c-de29195f6d70
target_uuid=GPU-a610f2f9-1387-88fd-7e51-e701958157aa
formal="$gpfs/formal_cuda/row4g_b32_20261124"
v4="$gpfs/numerical_al_v4_method_improvement_20261202"
lease="$formal/physical_gpu_leases/$target_uuid"

mkdir -p "$lease"
if [[ ! -e "$lease/physical-gpu-0.lock" ]]; then
    (set -o noclobber; : > "$lease/physical-gpu-0.lock") 2>/dev/null || test -f "$lease/physical-gpu-0.lock"
fi
cd "$night/source_task_c"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES="$target_uuid" CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$gpfs/environment/venv/bin/python" -u -m research.llm_numerical_overnight_20261205.task_c run \
    --contract research/llm_numerical_overnight_20261205/task_c_batches.json \
    --output "$night/task_c" \
    --anchor-root "$formal/trajectories" \
    --lease-root "$lease" \
    --hardware "$v4/hardware/$historical_uuid/v4_hardware_qualification.json" \
    --v4-phase-a "$v4/paired_runs/$historical_uuid/phase_A" \
    --gpu 0 "$@"
