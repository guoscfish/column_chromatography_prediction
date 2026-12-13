#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /1/column_chromatography_prediction/scientific_ivr_generalization_20261213/crossover_repeats
entry=release/research/scientific_ivr_generalization_20261213/crossover_repeats/run.sh
exec 8>.lane-0
flock -n 8
mkdir -p logs
for seed in 157 887 2357 6101 12203; do
    for start in 397 365; do
        target=$((start+32))
        done_file="output/groups/L${target}/seed_${seed}.json"
        if [[ -s "$done_file" ]]; then echo "sealed $seed $target"; continue; fi
        if [[ "$seed" != 157 ]]; then
            test -s output/pilot.json
            test -s output/groups/L429/seed_157.json
            test -s output/groups/L397/seed_157.json
        fi
        log=$(mktemp "logs/seed_${seed}_L${target}.XXXXXX")
        echo "$(date -Is) waiting $seed $target $log"
        flock -w 900 /1/column_chromatography_prediction/scientific_ivr_generalization_20261213/queue-gpu0.lock \
             bash "$entry" fit --start "$start" --seed "$seed" > "$log" 2>&1
        test -s "$done_file"
        echo "$(date -Is) passed $seed $target"
    done
    if [[ "$seed" == 157 && ! -s output/pilot.json ]]; then bash "$(dirname "$entry")/pilot.sh"; fi
done
