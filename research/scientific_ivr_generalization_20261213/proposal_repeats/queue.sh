#!/usr/bin/env bash
# Start only for the currently approved seed list and GPU 1 assignment.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
gpu_queue=/1/column_chromatography_prediction/scientific_ivr_generalization_20261213/queue-gpu1.lock
test -f "$gpu_queue"
test "$#" -gt 0
mkdir -p logs
exec 9>.dispatch.lock
flock -n 9
for seed in "$@"; do
  [[ $seed =~ ^(157|887|2357|6101|12203)$ ]]
  if [[ $seed != 157 ]]; then
    test -s evidence/seed_157/group.json
  fi
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  echo "$(date -Is)" "$seed" WAIT
  # Do not take either GPU lock while awaiting a score or an accepted primary fit.
  python3 -B - "$seed" <<'PY'
import json,sys,time
from pathlib import Path
s=int(sys.argv[1])
p=Path("../proposals")
f=p/f"scores/{s}.json"
while True:
    if Path("PAUSE").exists():
        raise SystemExit(75)
    if f.is_file():
        score=json.loads(f.read_bytes())
        if score["seed"]!=s or set(score["statuses"])!={"a","b"}:
            raise ValueError("unexpected sealed score")
        if all((p/f"summaries/{s}-{arm}.json").is_file() for arm in ("a","b")
               if score["statuses"][arm]=="ACCEPTED"):
            break
    time.sleep(25)
PY
  echo "$(date -Is)" "$seed" READY
  bash run.sh verify "$seed" >"logs/pre_${seed}_$stamp.log" 2>&1
  if [[ ! -s evidence/seed_$seed/group.json ]]; then
    test ! -e PAUSE
    echo "$(date -Is)" "$seed" QUEUED
    flock -w 900 "$gpu_queue" bash run.sh fit "$seed" 1 --limit 4 >"logs/fit_${seed}_$stamp.log" 2>&1
    echo "$(date -Is)" "$seed" RELEASED
    test -s "evidence/seed_$seed/group.json"
  fi
  bash run.sh verify "$seed" >"logs/post_${seed}_$stamp.log" 2>&1
  grep -Fq "$seed CLOSED" "logs/post_${seed}_$stamp.log"
  echo "$(date -Is)" "$seed" PASS
done
