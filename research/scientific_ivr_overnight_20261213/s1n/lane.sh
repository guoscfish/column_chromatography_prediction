#!/bin/bash
set -euo pipefail
umask 077
cd /1/column_chromatography_prediction/scientific_ivr_overnight_20261213/s1n
slot=$1; shift
exec 8>".lane-$slot"
flock -n 8
for seed in "$@"; do
  target=653
  if [[ "$seed" == pilot ]]; then seed=157; target=397; fi
  out=results/receipts/seed_${seed}_L${target}.json
  if [[ -s "$out" ]]; then echo "sealed $seed $target"; continue; fi
  log=$(mktemp "logs/${seed}_${target}.XXXXXX")
  date -Is; echo "start $seed $target $log"
  bash launch/research/scientific_ivr_overnight_20261213/s1n/run.sh fit "$slot" "$seed" "$target" > "$log" 2>&1
  test -s "$out"
  date -Is; echo "sealed $seed $target"
done
echo "lane $slot done"
