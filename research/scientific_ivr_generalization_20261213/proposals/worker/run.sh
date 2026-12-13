#!/bin/bash
set -euo pipefail
umask 077
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
export PAIR="$GPFS/scientific_ivr_generalization_20261213/proposals"
export BASE="$GPFS/scientific_ivr_overnight_20261213/sol"
export DRAW=$1
[[ $DRAW == a || $DRAW == b ]]
export SOL="$PAIR/$DRAW"
mkdir -p "$SOL"
export PYTHONPATH="$PAIR/worker:$BASE:$SHORT/science_execute_release_v2:$PYTHONPATH" MPLCONFIGDIR="$PAIR/mpl" CUDA_VISIBLE_DEVICES=''
cd "$PAIR/worker"
case "$2" in
 stage) exec "$PY" -m stage_first "$3";;
 smoke|accept|verify) exec "$PY" -m adapter "$2" "$3" 0;;
 score) exec "$PY" -m score "$3";;
 fit)
   test -s "$PAIR/scores/$3.json"
   exec flock -w 900 "$PAIR/../queue-gpu1.lock" "$PY" -m launch_fit "$3";;
 *) exit 2;;
esac
