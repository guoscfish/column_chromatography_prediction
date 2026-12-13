#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /1/column_chromatography_prediction/scientific_ivr_generalization_20261213/s2n
entry=release/research/scientific_ivr_generalization_20261213/s2n/run.sh
slot=$1; shift
[[ "$slot" == 0 || "$slot" == 1 ]]
exec 8>".lane-$slot"
flock -n 8
mkdir -p logs
for task in "$@"; do
    targets=(461 493 525 557 589 621 653)
    seed=$task
    if [[ "$task" == pilot ]]; then seed=157; targets=(461); fi
    for target in "${targets[@]}"; do
        out="results/receipts/seed_${seed}_L${target}.json"
        if [[ ! -s "$out" ]]; then
            log=$(mktemp "logs/gpu${slot}_${seed}_${target}.XXXXXX")
            echo "$(date -Is) waiting $seed $target $log"
            flock -w 900 "/1/column_chromatography_prediction/scientific_ivr_generalization_20261213/queue-gpu${slot}.lock" \
                  bash "$entry" fit "$slot" "$seed" "$target" > "$log" 2>&1
            test -s "$out"
            echo "$(date -Is) sealed $seed $target"
        fi
        if [[ "$seed/$target" == "157/461" && ! -s results/pilot.json ]]; then
            bash "$entry" verify --pilot
        fi
        test -s results/pilot.json
    done
done
