#!/usr/bin/env bash
set -euo pipefail

gpfs=${1:?GPFS project root}
deployment=${2:?new study source deployment}
task_d_deployment=${3:?qualified Task D source and data deployment}
deadline_input=${4:?safe cutoff as Unix seconds or absolute path to its trusted file}
scope=${5:-both}
case "$scope" in
    stage|pure|switch|both) ;;
    *) printf 'Expected stage, pure, switch, or both.\n' >&2; exit 2 ;;
esac

night="$gpfs/llm_numerical_overnight_20261205"
output="$gpfs/llm_numerical_revision_stagewise_20261206/a"
formal="$gpfs/formal_cuda/row4g_b32_20261124"
v3="$gpfs/numerical_al_v3_long_horizon_20261129/releases/bab9c9b2c6429ca3ea7e4ede0707234b4d9eb5fc2786982079885c6d6510b725"
v4="$gpfs/numerical_al_v4_method_improvement_20261202/source"
stage_a="$gpfs/numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card"
uuid=GPU-a610f2f9-1387-88fd-7e51-e701958157aa
lease="$formal/physical_gpu_leases/$uuid"
python="$gpfs/environment/venv/bin/python"
seeds=(157 887 2357 6101 12203)

test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 0)" = "$uuid"
test -f "$lease/physical-gpu-0.lock"
mkdir -p "$output"
exec 9>"$output/.controller-$scope.lock"
flock -n 9

export PYTHONPATH="$deployment:$task_d_deployment:$v4:$v3:$night/source_task_c:$gpfs/worktree"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$gpfs/worktree"

refresh_deadline() {
    deadline=$deadline_input
    if [[ "$deadline_input" == /* ]]; then deadline=$(<"$deadline_input"); fi
    if [[ ! "$deadline" =~ ^[1-9][0-9]{9}$ ]]; then
        printf 'Expected one Unix cutoff in seconds; got invalid deadline input.\n' >&2
        exit 2
    fi
}

node() {
    local exit_code=0
    refresh_deadline
    "$python" -u -m research.llm_numerical_revision_stagewise_20261206.continuation \
        --output "$output" --source "$night/task_d" --data-root "$task_d_deployment" \
        --anchor-root "$formal/trajectories" --stage-a "$stage_a" --lease-root "$lease" \
        --gpu 0 --deadline-unix "$deadline" "$@" || exit_code=$?
    if (( exit_code == 75 )); then
        sleep 10
        return 0
    fi
    return "$exit_code"
}

if [[ "$scope" == stage ]]; then
    node --mode stage --round 3
    exit 0
fi

pure_ready() {
    local round=$1 seed=$2 target directory request
    if [[ -f "$output/terminal_failures/$seed.json" ]]; then return 1; fi
    target=$(printf '%s/pure/rounds/B-%s/round_%02d' "$output" "$seed" "$((round + 1))")
    if [[ -f "$target/fit_receipt.json" && -f "$target/llm_state.json" ]] &&
         { (( round != 5 )) || [[ -f "$output/handoffs/$seed/manifest.json" ]]; }; then
        return 1
    fi
    directory="$output/outbox/a-formal-B-$seed-r$round"
    request="$directory/request.json"
    if [[ ! -f "$request" ]]; then
        node --mode stage --round "$round" --seeds "$seed" || exit $?
        return 0
    fi
    if [[ -f "$directory/unavailable.json" && ! -f "$directory/reconciled_provider_reply.json" ]] ||
       [[ -f "$directory-repair/unavailable.json" && ! -f "$directory-repair/reconciled_provider_reply.json" ]]; then
        return 1
    fi
    if [[ -f "$directory/accepted_proposal.json" ||
          -f "$directory-repair/provider_reply.json" ||
          -f "$directory-repair/reconciled_provider_reply.json" ||
          ! -f "$directory-repair/request.json" &&
          ( -f "$directory/provider_reply.json" || -f "$directory/reconciled_provider_reply.json" ) ]]; then
        node --mode advance --round "$round" --seeds "$seed" || exit $?
        return 0
    fi
    return 1
}

switch_ready() {
    local round=$1 seed=$2 target
    if [[ ! -f "$output/handoffs/$seed/manifest.json" ]]; then return 1; fi
    target=$(printf '%s/switch/rounds/IVR-%s/round_%02d' "$output" "$seed" "$((round + 1))")
    if [[ -f "$target/fit_receipt.json" ]]; then return 1; fi
    node --mode switch --round "$round" --seeds "$seed" || exit $?
}

pure_complete() {
    local seed
    for seed in "${seeds[@]}"; do
        if [[ -f "$output/terminal_failures/$seed.json" ]]; then continue; fi
        if [[ ! -f "$output/pure/rounds/B-$seed/round_10/llm_state.json" ]]; then return 1; fi
    done
}

switch_complete() {
    local seed
    for seed in "${seeds[@]}"; do
        if [[ -f "$output/terminal_failures/$seed.json" && ! -f "$output/handoffs/$seed/manifest.json" ]]; then
            continue
        fi
        if [[ ! -f "$output/switch/rounds/IVR-$seed/round_10/fit_receipt.json" ]]; then return 1; fi
    done
}

while refresh_deadline && (( $(date +%s) + 150 < deadline )); do
    if ! flock -n "$lease/physical-gpu-0.lock" true; then
        sleep 15
        continue
    fi
    if [[ "$scope" != switch ]]; then
        if pure_complete && { [[ "$scope" == pure ]] || switch_complete; }; then
            break
        fi
        for round in 3 4 5 6 7 8 9; do
            for seed in "${seeds[@]}"; do
                if (( round > 3 )); then
                    previous=$(printf '%s/pure/rounds/B-%s/round_%02d' "$output" "$seed" "$round")
                    if [[ ! -f "$previous/llm_state.json" ]]; then continue; fi
                fi
                if pure_ready "$round" "$seed"; then continue 3; fi
            done
        done
    fi
    if [[ "$scope" != pure ]] && (( $(date +%s) + 480 < deadline )); then
        if [[ "$scope" == switch ]] && switch_complete; then break; fi
        for round in 6 7 8 9; do
            for seed in "${seeds[@]}"; do
                if (( round > 6 )); then
                    previous=$(printf '%s/switch/rounds/IVR-%s/round_%02d' "$output" "$seed" "$round")
                    if [[ ! -f "$previous/fit_receipt.json" ]]; then continue; fi
                fi
                if switch_ready "$round" "$seed"; then continue 3; fi
            done
        done
    fi
    sleep 15
done
