#!/bin/bash
set -euo pipefail
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
export PAIR="$GPFS/scientific_ivr_generalization_20261213/proposals"
export BASE="$GPFS/scientific_ivr_overnight_20261213/sol"
export PYTHONPATH="$PAIR/worker:$BASE:$SHORT/science_execute_release_v2:$PYTHONPATH" MPLCONFIGDIR="$PAIR/mpl" CUDA_VISIBLE_DEVICES=''
cd "$PAIR/worker"
for DRAW in a b; do
  export DRAW SOL="$PAIR/$DRAW"
  "$PY" -B -u -m verify_pair "${1:-all}"
done
