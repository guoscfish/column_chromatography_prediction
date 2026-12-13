#!/usr/bin/env bash
# A single lane runs at most 5 bridge fits (separately), 25 switch and 5 D fits.
# Repeat the same command to re-enter only the unsealed stages.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$R"
slot=${1:?slot}
exec 9>"$R/.queue-$slot.lock"
flock -w 6000 9
timestamp=$(date +%Y%m%d_%H%M%S)
node() {
  local task=$1 seed=$2 budget=$3 result
  result="$R/switch/receipts/seed_${seed}_L${budget}.json"
  if [[ "$task" == revision ]]; then result="$R/revision/L$budget/seed_$seed/result.json"; fi
  if [[ -f "$result" ]]; then echo "sealed $task $seed $budget"; return; fi
  echo "$(date -Is) start $task $seed $budget"
  bash "$R/run.sh" "$slot" "$task" "$seed" "$budget" > "$R/logs/${timestamp}_${task}_${seed}_$budget.log" 2>&1
  test -s "$result"
  echo "$(date -Is) sealed $task $seed $budget"
}
case "${2:?queue mode}" in
  single)
    test "$(find "$R/parity" -name seed_parity.json | wc -l)" -eq 5
    test ! -e "$R/revision/L525/seed_157/intent.json"
    test -f "$R/switch/receipts/seed_157_L525.json"
    node revision 157 429
    for s in 157 887 2357 6101 12203; do node switch "$s" 653; done
    for s in 887 2357 6101 12203; do node revision "$s" 429; done
    ;;
  dual)
    [[ -f "$R/dual_lanes" ]]
    [[ "$(find "$R/parity" -name seed_parity.json | wc -l)" -eq 10 ]]
    if [[ "$slot" == 1 ]]; then
      node revision 157 525
      for s in 6101 12203; do node switch "$s" 653; done
    elif [[ "$slot" == 0 ]]; then
      for s in 157 887 2357; do node switch "$s" 653; done
      node revision 157 429
      for b in 429 525; do
        for s in 887 2357 6101 12203; do node revision "$s" "$b"; done
      done
    else exit 2; fi
    ;;
  *) exit 2;;
esac
echo "$(date -Is) done"
