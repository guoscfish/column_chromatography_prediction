#!/usr/bin/env bash
set -euo pipefail
umask 077

study=${1:?new GPFS study root}
overlay=${2:?continuation source root}
frozen=${3:?previous study source root}
pilot=${4:?pilot-compatible source root}
uuid=${5:?confirmed physical UUID}
cutoff=${6:?worker cutoff in Unix seconds}
gpu=${7:-0}
output="$study/experiment"
state="$output/n0-continuation/$uuid"
worker="$overlay/research/scientific_active_learning_agent_20261207/eit_queue.sh"
mkdir -p "$state"
exec 9>"$state/queue.lock"
flock -n 9

# The study lock is shared across hosts and covers an already-running old round.
while [[ -f "$output/.N0.lock" ]] && ! flock -n "$output/.N0.lock" true; do
    (( $(date +%s) + 150 < cutoff )) || exit 0
    sleep 5
done

for budget in 397 429 461 493 525 557 589 621 653; do
    for seed in 2357 6101 12203; do
        (( $(date +%s) + 150 < cutoff )) || exit 0
        while [[ -f "$state/pause_for_scientific_worker" ]]; do
            (( $(date +%s) + 150 < cutoff )) || exit 0
            sleep 5
        done
        printf -v node 'round_%02d' "$(( (budget - 333) / 32 ))"
        receipt="$output/trajectories/N0-$seed/$node/fit_receipt.json"
        [[ ! -f "$receipt" ]] || continue
        log=$(mktemp "$state/seed-${seed}-L${budget}.XXXXXX.log")
        printf '%s batch queued seed=%s budget=%s log=%s\n' "$(date -Is)" "$seed" "$budget" "$log"
        if ! /bin/bash "$worker" "$study" "$overlay" "$frozen:$pilot" "$gpu" "$uuid" "$cutoff" n0 \
            --seeds "$seed" --target "$budget" >"$log" 2>&1; then
            printf 'N0 step exited unsuccessfully. See %s\n' "$log" >&2
            exit 1
        fi
        if [[ ! -f "$receipt" ]]; then
            printf 'N0 stopped before sealing seed %s L%s. See %s\n' "$seed" "$budget" "$log"
            exit 0
        fi
    done
done
printf '%s all five N0 seeds reached L653\n' "$(date -Is)"
