#!/bin/bash
set -euo pipefail
umask 077
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
export Y=$GPFS/scientific_ivr_overnight_20261213/s1n
export PYTHONPATH=$Y/launch:$PYTHONPATH MPLCONFIGDIR=$Y/mpl CUDA_VISIBLE_DEVICES=''
module=research.scientific_ivr_overnight_20261213.s1n
cd "$Y/launch"
args=(--source "$SOURCE" --stage-a "$STAGE" --anchor-root "$FORMAL/trajectories" --output "$Y/results")
case "$1" in
  smoke) exec "$PY" -m "$module.smoke" ;;
  audit) exec "$PY" -m "$module.extend" --seed "$2" --audit-only "${args[@]}" ;;
  verify) shift; exec "$PY" -m "$module.verify" "$@" ;;
  fit)
    slot=$2; seed=$3; budget=$4
    gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$slot")
    [[ "$gpu" == GPU-ac1a4c81-6e5d-c41e-1394-218af25c9556 || "$gpu" == GPU-8e00723b-d322-e0a4-6409-bfadc77bd4d6 ]]
    [[ "$seed/$budget" == "157/397" || -f "$Y/results/receipts/seed_157_L397.json" ]]
    export CUDA_VISIBLE_DEVICES=$gpu
    exec "$PY" -m "$module.extend" --seed "$seed" --target "$budget" "${args[@]}" --gpu "$slot" \
      --lease-root "$FORMAL/physical_gpu_leases/$gpu" --parity "$R/parity/$gpu/hardware_parity.json" --deadline "$(($(date +%s)+7200))"
    ;;
  *) exit 2 ;;
esac
