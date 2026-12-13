#!/usr/bin/env bash
# Cooperatively share GPU 1 one seed at a time. The official physical lock is still mandatory.
set -euo pipefail
umask 077
cd /1/column_chromatography_prediction/scientific_ivr_generalization_20261213/crossover
entry=release/research/scientific_ivr_generalization_20261213/crossover/run.sh
mkdir -p logs
exec 8>.lane-1
flock -n 8
for seed in 157 887 2357 6101 12203; do
    if [[ -s "results/receipts/seed_${seed}_L429.json" && -s results/pilot.json ]]; then
        echo "sealed $seed"
        continue
    fi
    log=$(mktemp "logs/seed_${seed}.XXXXXX")
    echo "$(date -Is) waiting seed $seed $log"
    flock -w 900 /1/column_chromatography_prediction/scientific_ivr_generalization_20261213/queue-gpu1.lock \
          bash "$entry" fit 1 "$seed" > "$log" 2>&1
    test -s "results/receipts/seed_${seed}_L429.json"
    test -s results/pilot.json
    echo "$(date -Is) passed seed $seed"
done
