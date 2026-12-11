#!/usr/bin/env bash
set -euo pipefail

# The first qualified idle card claims the still-unstarted D/E tail on GPFS.
base=${1:?GPFS project root}
port=${2:?EIT port}
release=${3:?source release}
profile=${4:-fusion-and-utility}
ensemble_predecessor=${5:-ensemble}
budget_worker=${6:-native}
root="$base/numerical_al_v5_comprehensive_20261209"
formal="$base/formal_cuda/row4g_b32_20261124"
study="$base/scientific_active_learning_agent_20261207"
night="$base/llm_numerical_overnight_20261205"
dispatch="$root/shared_tail"
case "$profile" in
    fusion-and-utility) ;;
    utility-only) dispatch="$root/shared_tail_utility" ;;
    *) exit 2 ;;
esac
card="$root/card_$port"
output="$root/card_42058"
python="$base/environment/venv/bin/python"
module=studies.active_learning.numerical_al_v5_comprehensive_20261209
authorization="$release/studies/active_learning/numerical_al_v3_long_horizon_20261129/reports/evidence/extension_authorization.json"

case "$port" in
    42058)
        expected=GPU-5f7ff664-939c-b7c4-c3a7-21ffd14ac07f
        predecessor=continuation
        last_job=fixed_reference_full
        terminal="$card/fixed_reference_full/complete.json"
        parity="$root/hardware/$expected/hardware_parity.json"
        if [[ "$profile" == utility-only ]]; then
            last_job=fixed_reference_late
            terminal="$card/fixed_reference_late/complete.json"
        fi
        ;;
    42111)
        expected=GPU-0e1e1de5-432b-d649-2272-2e526ce6b2b4
        predecessor=ensemble
        last_job=ensemble_middle
        terminal="$card/committee_and_representation/ensemble_middle/complete.json"
        if [[ "$profile" == utility-only && "$ensemble_predecessor" == hybrid-k3 ]]; then
            last_job=hybrid_k3_control
            terminal="$card/committee_and_representation/hybrid/complete.json"
        fi
        parity="$study/experiment/hardware/$expected/hardware_parity.json"
        ;;
    42055)
        [[ "$profile" == utility-only ]]
        expected=GPU-3622e954-8ac2-855a-a506-7ea0f1729122
        predecessor=parity
        last_job=hardware_parity
        parity="$root/hardware/$expected/hardware_parity.json"
        terminal="$parity"
        ;;
    *) exit 2 ;;
esac

lease=("$formal/physical_gpu_leases/$expected"/physical-gpu-*.lock)
[[ ${#lease[@]} == 1 && -f ${lease[0]} && -s "$authorization" ]]
if [[ "$port" != 42055 ]]; then test -s "$parity"; fi
[[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 0)" == "$expected" ]]
cd "$base/worktree"

predecessor_finished() {
    local pid
    if [[ "$port" == 42111 && "$ensemble_predecessor" == hybrid-k3 && ! -s "$terminal" ]]; then
        return 1
    fi
    if [[ ! -s "$terminal" ]] &&
        ! awk -v task="$last_job" '$2==task && $3~/^[0-9]+$/ {done=1} END {exit !done}' "$card/jobs.tsv" 2>/dev/null; then
        return 1
    fi
    read -r pid < "$card/$predecessor.pid"
    [[ "$pid" =~ ^[0-9]+$ ]] || return 1
    if [[ ! -r "/proc/$pid/status" ]]; then return 0; fi
    awk '$1=="State:" {exit ($2!="Z")}' "/proc/$pid/status"
}

while [[ ! -s "$dispatch/armed.json" ]]; do sleep 15; done
while ! predecessor_finished; do
    if [[ -s "$dispatch/owner.json" ]]; then exit 0; fi
    if [[ "$port" == 42055 && ! -s "$parity" ]]; then
        read -r parity_pid < "$card/parity.pid"
        if [[ ! -r "/proc/$parity_pid/status" ]] || awk '$1=="State:" {exit ($2!="Z")}' "/proc/$parity_pid/status"; then
            printf 'Hardware parity ended without a completion receipt on %s\n' "$port" >&2
            exit 1
        fi
    fi
    sleep 30
done
if [[ "$port" == 42055 ]]; then
    "$python" - "$parity" "$expected" <<'PY'
import json
import sys

receipt = json.load(open(sys.argv[1]))
if (receipt['status'], receipt['gpu_uuid'], receipt['passed_seeds']) != (
    'PASS', sys.argv[2], [157, 887, 2357, 6101, 12203]
):
    raise SystemExit('New device did not pass five-seed hardware parity')
PY
fi

# GPFS must arbitrate the pathname creation across hosts, where flock alone is insufficient.
if [[ ! -s "$dispatch/owner.json" ]]; then
    candidate=$(mktemp "$dispatch/.owner-$port.XXXXXX")
    printf '{"port":%s,"gpu_uuid":"%s","claimed_at":"%s"}\n' "$port" "$expected" "$(date -Is)" > "$candidate"
    if ! ln "$candidate" "$dispatch/owner.json" 2>/dev/null; then
        [[ -s "$dispatch/owner.json" ]] || exit 3
    fi
fi
owner=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["gpu_uuid"])' "$dispatch/owner.json")
[[ "$owner" == "$expected" && ! -s "$dispatch/complete.json" ]] || exit 0
exec 8>"$dispatch/local-$port.lock"
flock -n 8 || exit 0

device=(--gpu 0 --lease-file "${lease[0]}" --hardware-parity "$parity" --parity-source "$night/task_d")
common=(--v3 "$base/numerical_al_v3_long_horizon_20261129/trajectories_a100"
    --stage-a "$base/numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card"
    --anchor-root "$formal/trajectories" "${device[@]}")

run_job() {
    local name=$1 code
    shift
    printf '%s\t%s\tSTART\t%s\n' "$(date -Is)" "$name" "$port" >> "$output/jobs.tsv"
    if "$python" -u "$@" >> "$output/$name.log" 2>&1; then code=0; else code=$?; fi
    printf '%s\t%s\t%d\t%s\n' "$(date -Is)" "$name" "$code" "$port" >> "$output/jobs.tsv"
    return "$code"
}

failed=0
if [[ "$profile" == fusion-and-utility ]]; then
    for phase in fusion_core fusion_fl; do
        if [[ ! -s "$output/committee_and_representation/$phase/complete.json" ]]; then
            run_job "$phase" -m "$module.run_ensemble_fusion" --phase "$phase" \
                --output "$output/committee_and_representation" "${common[@]}" || failed=1
        fi
    done
fi
e="$output/batch_utility"
utility_worker=run_task_e
repeat_worker=repeat_utility_fits
if [[ "$budget_worker" == long ]]; then
    utility_worker=run_task_e_long
    repeat_worker=repeat_utility_fits_long
fi
if [[ ! -s "$e/run_completion.json" ]]; then
    run_job batch_utility -m "$module.$utility_worker" --output "$e" \
        --archive-authorization "$authorization" --committee-cache "$card/nested_committee_cache" \
        "${common[@]}" || failed=1
fi
if [[ -s "$e/run_completion.json" ]]; then
    run_job utility_analysis -m "$module.analyze_task_e" --shard "$e" \
        --output "$output/utility_analysis" || failed=1
    if [[ ! -s "$output/utility_repeats/complete.json" ]]; then
        run_job utility_repeats -m "$module.$repeat_worker" --shard "$e" \
            --output "$output/utility_repeats" "${device[@]}" || failed=1
    fi
fi
if (( failed )); then
    date -Is > "$dispatch/needs_recovery"
    exit 1
fi
rm -f -- "$dispatch/needs_recovery"
printf '{"port":%s,"completed_at":"%s"}\n' "$port" "$(date -Is)" > "$dispatch/.complete.tmp"
mv "$dispatch/.complete.tmp" "$dispatch/complete.json"
