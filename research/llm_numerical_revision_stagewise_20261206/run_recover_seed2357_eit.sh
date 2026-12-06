#!/usr/bin/env bash
set -euo pipefail

gpfs=${1:?GPFS project root}
study="$gpfs/llm_numerical_revision_stagewise_20261206"
recovery="$study/deploy_recovery_2357"
original_deploy="$study/deploy"
original="$study/a"
output="$study/a_recovery_2357"
deadline_path="$study/compute_safe_deadline.unix"
mode=${2:-both}
case "$mode" in
    stage|both) ;;
    *) printf 'Expected stage or both.\n' >&2; exit 2 ;;
esac

night="$gpfs/llm_numerical_overnight_20261205"
data="$night/source_task_d_20261206"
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
exec 9>"$output/.coordinator.lock"
flock -n 9
export PYTHONPATH="$recovery:$original_deploy:$data:$v4:$v3:$night/source_task_c:$gpfs/worktree"
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$gpfs/worktree"

refresh_deadline() {
    deadline=$(<"$deadline_path")
    [[ "$deadline" =~ ^[1-9][0-9]{9}$ ]] || exit 2
}

node() {
    local result=0
    refresh_deadline
    "$python" -u -m research.llm_numerical_revision_stagewise_20261206.recover_seed2357 \
        --output "$output" --original "$original" --source "$night/task_d" --data-root "$data" \
        --anchor-root "$formal/trajectories" --stage-a "$stage_a" --lease-root "$lease" \
        --gpu 0 --deadline-unix "$deadline" "$@" || result=$?
    return "$result"
}

if [[ "$mode" == stage ]]; then
    node --mode stage --round 5
    exit 0
fi

while refresh_deadline && (( $(date +%s) + 150 < deadline )); do
    if [[ -f "$output/complete.json" ]]; then break; fi
    if ! flock -n "$lease/physical-gpu-0.lock" true; then
        sleep 10
        continue
    fi
    if [[ ! -f "$output/outbox/a1-formal-B-2357-r5/replay_binding.json" ]]; then
        result=0
        node --mode stage --round 5 || result=$?
        if (( result != 0 && result != 75 )); then exit "$result"; fi
        sleep 2
        continue
    fi

    for round in 5 6 7 8 9; do
        source=$(printf '%s/pure/rounds/B-2357/round_%02d' "$output" "$round")
        target=$(printf '%s/pure/rounds/B-2357/round_%02d' "$output" "$((round + 1))")
        if [[ ! -f "$source/llm_state.json" ]]; then continue; fi
        if [[ -f "$target/fit_receipt.json" && -f "$target/llm_state.json" ]] &&
            { (( round != 5 )) || [[ -f "$output/handoffs/2357/manifest.json" ]]; }; then
            continue
        fi
        job="$output/outbox/a1-formal-B-2357-r$round"
        result=0
        if [[ ! -f "$job/request.json" ]]; then
            node --mode stage --round "$round" || result=$?
        elif [[ -f "$job/accepted_proposal.json" ]] ||
            { [[ ! -f "$job/unavailable.json" || -f "$job/reconciled_provider_reply.json" ]] &&
              [[ ! -f "$job-repair/unavailable.json" || -f "$job-repair/reconciled_provider_reply.json" ]] &&
              { [[ -f "$job-repair/provider_reply.json" || -f "$job-repair/reconciled_provider_reply.json" ]] ||
                { [[ ! -f "$job-repair/request.json" ]] &&
                  [[ -f "$job/provider_reply.json" || -f "$job/reconciled_provider_reply.json" ]]; }; }; }; then
            node --mode advance --round "$round" || result=$?
        else
            continue
        fi
        if (( result != 0 && result != 75 )); then exit "$result"; fi
        if (( result == 75 )); then sleep 10; fi
        continue 2
    done

    if [[ -f "$output/handoffs/2357/manifest.json" ]] && (( $(date +%s) + 480 < deadline )); then
        for round in 6 7 8 9; do
            target=$(printf '%s/switch/rounds/IVR-2357/round_%02d' "$output" "$((round + 1))")
            if [[ -f "$target/fit_receipt.json" ]]; then continue; fi
            result=0
            node --mode switch --round "$round" || result=$?
            if (( result != 0 && result != 75 )); then exit "$result"; fi
            if (( result == 75 )); then sleep 10; fi
            continue 2
        done
    fi
    sleep 10
done
