#!/usr/bin/env bash
# Run on EIAS. Slot, operation, seed, target (switch) or origin (revision).
set -euo pipefail
source "$(dirname "$0")/env.sh"
slot=${1:?slot}; task=${2:?task}; seed=${3:?seed}; budget=${4:?budget}
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$slot")
lease="$FORMAL/physical_gpu_leases/$uuid"
bridge="$R/parity/$uuid/hardware_parity.json"
module=research.scientific_ivr_complementarity_20261212
[[ -f "$bridge" ]]
export CUDA_VISIBLE_DEVICES=$uuid
args=(--seed "$seed" --gpu "$slot" --lease-root "$lease" --parity "$bridge" --deadline "${DEADLINE:-$(($(date +%s)+14400))}")
# A queue started before the second qualification yields jobs assigned to slot 1.
if [[ -e "$R/dual_lanes" && "$slot" == 0 && "$task" == switch && ( "$seed" == 6101 || "$seed" == 12203 ) ]]; then
  echo "Seed $seed reserved for the qualified second lane"
  exit 75
fi
date -Is
case "$task" in
  switch|check)
    if [[ "$task" == check ]]; then args+=(--check-only); fi
    if [[ "$seed" != 157 || "$budget" != 525 ]]; then test -f "$R/switch/receipts/seed_157_L525.json"; fi
    "$PY" -m "$module.switch_continue" --source "$SOURCE" --short-root "$SHORT/counterfactual_s_origin" \
        --admission "$SHORT/release_v3/research/lmabo_adaptive_acquisition_20261209/gpfs_admission_20261211.json" \
        --stage-a "$STAGE" --anchor-root "$FORMAL/trajectories" --output "$R/switch" --target "$budget" "${args[@]}"
    ;;
  revision)
    if [[ "$seed" != 157 ]]; then test -f "$R/revision/L$budget/seed_157/result.json"; fi
    "$PY" -m "$module.revision_adapter" fit --budget "$budget" "${args[@]}"
    ;;
  *) exit 2 ;;
esac
date -Is
