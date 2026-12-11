#!/usr/bin/env bash
set -euo pipefail

base=${1:?project root}
root=${2:?V5 task root}
python=${3:?qualified interpreter}
lane=${4:?GPU lane}
module=studies.active_learning.numerical_al_v5_comprehensive_20261209
formal="$base/formal_cuda/row4g_b32_20261124"
parity_source="$base/llm_numerical_overnight_20261205/task_d"
card="$root/card_$lane"
output="$root/dispatch_20261210"
slot=0
case "$lane" in
    idt_first)
        output="$root/dispatch_42042"
        uuid=GPU-6b59d6fc-27b5-452c-c42d-967269823e3b
        parity="$root/fixed_first/hardware/hardware_parity.json"
        ;;
    idt_second)
        output="$root/dispatch_42042"
        slot=1
        uuid=GPU-339921cb-542f-11c9-4a5a-2d9b5a0aa5f4
        parity="$root/fusion/hardware/hardware_parity.json"
        ;;
    42055)
        uuid=GPU-3622e954-8ac2-855a-a506-7ea0f1729122
        parity="$root/hardware/$uuid/hardware_parity.json"
        ;;
    42058)
        uuid=GPU-5f7ff664-939c-b7c4-c3a7-21ffd14ac07f
        parity="$root/hardware/$uuid/hardware_parity.json"
        ;;
    42071)
        uuid=GPU-8e717cff-4dcb-a0a1-b8c8-2cd79d37919f
        parity="$root/hardware/$uuid/hardware_parity.json"
        ;;
    42111)
        uuid=GPU-0e1e1de5-432b-d649-2272-2e526ce6b2b4
        parity="$base/scientific_active_learning_agent_20261207/experiment/hardware/$uuid/hardware_parity.json"
        ;;
    *) exit 2 ;;
esac

[[ "$(nvidia-smi -i "$slot" --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]]
lease=("$formal/physical_gpu_leases/$uuid"/physical-gpu-*.lock)
[[ ${#lease[@]} == 1 && -f ${lease[0]} && -s "$parity" && -x "$python" ]]
common=(--v3 "$base/numerical_al_v3_long_horizon_20261129/trajectories_a100"
    --stage-a "$base/numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card"
    --anchor-root "$formal/trajectories" --gpu "$slot" --lease-file "${lease[0]}"
    --hardware-parity "$parity" --parity-source "$parity_source")
exec 8>"$output/$lane.lock"
flock -n 8
cd "$base/worktree"

wait_worker() {
    local pid
    read -r pid < "$1"
    [[ "$pid" =~ ^[1-9][0-9]*$ ]]
    while [[ -r "/proc/$pid/status" ]] &&
        ! awk '$1=="State:" {exit ($2!="Z")}' "/proc/$pid/status"; do sleep 20; done
}

wait_sealed() {
    local terminal=$1
    wait_worker "$2"
    if [[ ! -s "$terminal" ]]; then
        printf '%s missing predecessor seal: %s\n' "$(date -Is)" "$terminal" >&2
        return 1
    fi
}

run_job() {
    local name=$1 terminal=$2 entry=$3
    shift 3
    if [[ -s "$terminal" ]]; then return; fi
    printf '%s %s starts on %s\n' "$(date -Is)" "$name" "$uuid"
    "$python" -u -m "$module.$entry" "${common[@]}" "$@" >> "$output/$name.log" 2>&1
    test -s "$terminal"
    printf '%s %s sealed\n' "$(date -Is)" "$name"
}

c2() {
    local name="c2_$1"
    run_job "$name" "$output/$name/complete.json" run_fixed_reference_long \
        --mode full --seed "$1" --output "$output/$name"
}

early() {
    local name="b3_early_$1"
    shift
    run_job "$name" "$output/$name/ensemble_early/complete.json" run_ensemble_fusion \
        --phase ensemble_early --seeds "$@" --output "$output/$name"
}

case "$lane" in
    idt_first)
        wait_sealed "$output/c2_157/complete.json" "$output/c2_157.pid"
        c2 887
        job="$root/rebalance/middle"
        mkdir -p "$job"
        if [[ ! -s "$job/owner.tsv" ]]; then
            candidate=$(mktemp "$job/.owner.XXXXXX")
            printf '%s\tfixed_first\t0\t%s\n' "$uuid" "$(date -Is)" > "$candidate"
            ln "$candidate" "$job/owner.tsv" || test -s "$job/owner.tsv"
            rm -f -- "$candidate"
        fi
        read -r owner _ < "$job/owner.tsv"
        [[ "$owner" == "$uuid" ]]
        run_job b3_middle "$job/results/ensemble_middle/complete.json" run_ensemble_fusion \
            --phase ensemble_middle --output "$job/results"
        ;;
    idt_second)
        wait_sealed "$root/rebalance/residual_12203/results/trajectory_complete.json" "$output/residual_12203.pid"
        c2 12203
        ;;
    42055)
        dispatch="$root/shared_tail_utility"
        wait_worker "$dispatch/waiter_42055.pid"
        if [[ ! -s "$dispatch/complete.json" ]]; then
            printf '%s resuming long-budget Task E on original 42055\n' "$(date -Is)"
            bash "$(dirname "$0")/dispatch_shared_tail.sh" "$base" 42055 "$root/release_idt_handoff_01" utility-only ensemble long
        fi
        test -s "$dispatch/complete.json"
        run_job residual_6101 "$output/residual_6101/trajectory_complete.json" run_residual \
            --task trajectory --seeds 6101 --diagnostics "$root/card_42058/crossfit" --output "$output/residual_6101"
        ;;
    42058)
        wait_sealed "$card/residual/trajectory_subset_complete.json" "$card/residual_rebalance.pid"
        archive="$root/release_idt_handoff_01/studies/active_learning/numerical_al_v3_long_horizon_20261129/reports/evidence/extension_authorization.json"
        run_job fixed_reference_late "$card/fixed_reference_late/complete.json" run_fixed_reference_long \
            --mode late --archive-authorization "$archive" --output "$card/fixed_reference_late"
        c2 6101
        early first 157 887 2357
        ;;
    42071)
        receipt="$output/b3_early_second_handoff.tsv"
        read -r owner _ < "$receipt"
        [[ "$owner" == "$uuid" ]]
        early second 6101 12203
        ;;
    42111)
        wait_sealed "$card/committee_and_representation/hybrid/complete.json" "$card/ensemble.pid"
        c2 2357
        early second 6101 12203
        ;;
esac
