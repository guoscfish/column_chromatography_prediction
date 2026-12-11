#!/usr/bin/env bash
set -euo pipefail

base=${1:?IDT project root}
run=${2:?IDT experiment root}
python=${3:?qualified interpreter}
lane=${4:?existing lane}
slot=${5:?physical slot}
uuid=${6:?physical UUID}
predecessor=${7:?original local worker PID}
module=studies.active_learning.numerical_al_v5_comprehensive_20261209
queue="$run/rebalance"
formal="$base/formal_cuda/row4g_b32_20261124"
parity="$run/$lane/hardware/hardware_parity.json"
lease="$formal/physical_gpu_leases/$uuid/physical-gpu-$slot.lock"

[[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$slot")" == "$uuid" ]]
[[ -s "$parity" && -f "$lease" && -x "$python" && "$predecessor" =~ ^[0-9]+$ ]]
exec 8>"$queue/dispatcher-$lane.lock"
flock -n 8
cd "$base/worktree"
while [[ ! -s "$queue/armed.json" ]]; do sleep 15; done
while [[ -r "/proc/$predecessor/status" ]] &&
    ! awk '$1=="State:" {exit ($2!="Z")}' "/proc/$predecessor/status"; do
    sleep 20
done
if [[ ! -s "$run/$lane/complete.json" ]]; then
    printf '%s predecessor %s exited without completion\n' "$(date -Is)" "$lane" >&2
    exit 1
fi

common=(--v3 "$base/numerical_al_v3_long_horizon_20261129/trajectories_a100"
    --stage-a "$base/numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card"
    --anchor-root "$formal/trajectories" --gpu "$slot" --lease-file "$lease"
    --hardware-parity "$parity" --parity-source "$base/llm_numerical_overnight_20261205/task_d")
printf '%s %s is available\n' "$(date -Is)" "$lane"

for name in residual_12203 residual_6101 early_first early_second middle; do
    job="$queue/$name"
    mkdir -p "$job"
    [[ ! -s "$job/complete.json" ]] || continue
    candidate=$(mktemp "$job/.owner.XXXXXX")
    printf '%s\t%s\t%s\t%s\n' "$uuid" "$lane" "$slot" "$(date -Is)" > "$candidate"
    if ! ln "$candidate" "$job/owner.tsv" 2>/dev/null; then
        [[ -s "$job/owner.tsv" ]] || exit 1
    fi
    rm -f -- "$candidate"
    read -r owner _ < "$job/owner.tsv"
    [[ "$owner" == "$uuid" ]] || continue

    case "$name" in
        residual_12203|residual_6101)
            entry=run_residual
            args=(--task trajectory --seeds "${name#residual_}" --diagnostics "$queue/common_residual_diagnostics")
            terminal="$job/results/trajectory_complete.json"
            ;;
        early_first|early_second|middle)
            entry=run_ensemble_fusion
            case "$name" in
                early_first) phase=ensemble_early; seeds=(157 887 2357) ;;
                early_second) phase=ensemble_early; seeds=(6101 12203) ;;
                middle) phase=ensemble_middle; seeds=(157 887 2357 6101 12203) ;;
            esac
            args=(--phase "$phase" --seeds "${seeds[@]}")
            terminal="$job/results/$phase/complete.json"
            ;;
    esac
    printf '%s %s starts on %s\n' "$(date -Is)" "$name" "$uuid"
    if [[ ! -s "$terminal" ]]; then
        if ! "$python" -u -m "$module.$entry" --output "$job/results" "${args[@]}" "${common[@]}" \
            >> "$job/worker.log" 2>&1; then
            printf '%s %s failed on %s\n' "$(date -Is)" "$name" "$uuid" > "$job/needs_recovery"
            continue
        fi
    fi
    [[ -s "$terminal" ]]
    rm -f -- "$job/needs_recovery"
    printf '{"job":"%s","gpu_uuid":"%s","completed_at":"%s"}\n' \
        "$name" "$uuid" "$(date -Is)" > "$job/.complete.tmp"
    mv "$job/.complete.tmp" "$job/complete.json"
done
