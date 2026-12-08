#!/usr/bin/env bash
set -euo pipefail
umask 077

study=${1:?new GPFS study root}
deploy=${2:?new approved source deployment}
pilot_deploy=${3:?checked source used by six-run pilot}
gpu=${4:?physical GPU index}
expected_uuid=${5:?confirmed GPU UUID}
cutoff=${6:?latest worker cutoff in Unix seconds}
operation=${7:?stage, candidate, p1, h1, a1, a1-replay, h2, or n0}
shift 7
case "$operation" in
    stage|candidate|p1|h1|a1|a1-replay|h2|n0) ;;
    *) printf 'Unknown GPU operation %s\n' "$operation" >&2; exit 2 ;;
esac

base=$(dirname "$study")
night="$base/llm_numerical_overnight_20261205"
formal="$base/formal_cuda/row4g_b32_20261124"
v4="$base/numerical_al_v4_method_improvement_20261202"
v3="$base/numerical_al_v3_long_horizon_20261129/releases/bab9c9b2c6429ca3ea7e4ede0707234b4d9eb5fc2786982079885c6d6510b725"
stage_a="$base/numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card"
stagewise="$base/llm_numerical_revision_stagewise_20261206/deploy"
lease="$formal/physical_gpu_leases/$expected_uuid"
out="$study/experiment"
replay="$out/hardware/$expected_uuid/hardware_parity.json"
if [[ ! -f "$replay" ]]; then
    replay="$out/hardware/hardware_parity.json"
fi
python="$base/environment/venv/bin/python"
module=research.scientific_active_learning_agent_20261207
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$gpu")" = "$expected_uuid"
test -f "$lease/physical-gpu-$gpu.lock"
test "$(date +%s)" -lt "$cutoff"
test -f "$replay"
export CUDA_VISIBLE_DEVICES="$expected_uuid" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$deploy:$pilot_deploy:$night/source_task_d_20261206:$stagewise:$v4/source:$v3:$night/source_task_c:$base/worktree"
cd "$base/worktree"

common=(--output "$out" --source "$night/task_d" --anchor-root "$formal/trajectories" --stage-a "$stage_a"
        --lease-root "$lease" --gpu "$gpu" --hardware-parity "$replay" --deadline-unix "$cutoff")
data=(--data-root "$night/source_task_d_20261206")
case "$operation" in
    stage)
        "$python" -m "$module.run" a1 "${common[@]}" "${data[@]}" --mode stage --round 0
        "$python" -m "$module.run" h1 "${common[@]}" "${data[@]}" --mode stage --round 0
        ;;
    candidate)
        "$python" -m "$module.run" a-screen --pilot "$study/track_a_pilot" \
            --screen "$deploy/research/scientific_active_learning_agent_20261207/track_a_numerical/method_screen_full_pool_results.json" \
            --output "$study/track_a_candidate" --v4 "$v4/paired_runs/GPU-96f867df-160e-9c31-0c4c-de29195f6d70" \
            --task-b "$night/task_b" --lease-root "$lease" --gpu "$gpu"
        ;;
    p1|h1|a1|h2) "$python" -m "$module.run" "$operation" "${common[@]}" "${data[@]}" "$@" ;;
    a1-replay) "$python" -m "$module.a1_replay_worker" run -- "${common[@]}" "${data[@]}" "$@" ;;
    n0) "$python" -m "$module.run" n0 "${common[@]}" "$@" ;;
esac
