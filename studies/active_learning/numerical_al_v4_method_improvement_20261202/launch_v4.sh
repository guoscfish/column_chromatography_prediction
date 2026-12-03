#!/usr/bin/env bash
set -euo pipefail

# Invoke with nohup after inspecting the live card and existing GPFS lease.
base=${1:?GPFS project root required}
release=${2:?qualified historical source root required}
gpu=${3:?nvidia-smi index required}
expected_uuid=${4:?verified physical GPU UUID required}

study="$base/numerical_al_v4_method_improvement_20261202"
v3="$base/numerical_al_v3_long_horizon_20261129/trajectories_a100"
stage="$base/numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card"
formal="$base/formal_cuda/row4g_b32_20261124"
lease="$formal/physical_gpu_leases/$expected_uuid"
hardware_dir="$study/hardware/$expected_uuid"
hardware="$hardware_dir/v4_hardware_qualification.json"
run="$study/paired_runs/$expected_uuid"
source="$study/source"
frozen="$study/frozen_states"
module=studies.active_learning.numerical_al_v4_method_improvement_20261202
python="$base/environment/venv/bin/python"
phase_d="$source/studies/active_learning/numerical_al_v4_method_improvement_20261202/PURELLM_PHASE_D_BATCHES.json"

export PYTHONPATH="$source:$release:$base/worktree"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MPLCONFIGDIR="$study/mpl"
cd "$base/worktree"
for ((tick=0; tick<180; tick++)); do
    actual_uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$gpu")
    [[ "$actual_uuid" == "$expected_uuid" ]]
    if [[ -s "$hardware" && -s "$frozen/seed_157.json" && -s "$frozen/seed_887.json" && -s "$frozen/seed_2357.json" &&
          -s "$frozen/seed_6101.json" && -s "$frozen/seed_12203.json" ]]; then
        break
    fi
    sleep 10
done

for phase in A B D; do
    options=()
    if [[ "$phase" == D ]]; then options=(--phase-options "$phase_d"); fi
    "$python" -m "$module.run_v4" --phase "$phase" --output "$run" --v3 "$v3" --stage-a "$stage" \
        --anchor-root "$formal/trajectories" --lease-root "$lease" --hardware "$hardware" --frozen "$frozen" \
        --gpu "$gpu" "${options[@]}"
    "$python" -m "$module.summarize_v4" --run "$run" --output "$study/analysis/$expected_uuid"
done
