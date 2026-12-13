#!/usr/bin/env bash
# EIAS only. No network, API client or credentials.
set -euo pipefail
umask 077
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
export SOL="$GPFS/scientific_ivr_overnight_20261213/sol"
export PYTHONPATH="$SOL:$SHORT/science_execute_release_v2:$PYTHONPATH"
export MPLCONFIGDIR="$SOL/mpl"
mode=${1:?stage, accept, smoke, fit or verify}
seed=${2:?seed}
round=${3:-0}
export CUDA_VISIBLE_DEVICES=''
if [[ "$mode" == fit ]]; then
  export CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 1)"
fi
if [[ "$mode" == stage && "$round" == 0 ]]; then
  exec "$PY" -u "$SOL/stage_first.py" "$seed"
fi
exec "$PY" -u "$SOL/adapter.py" "$mode" "$seed" "$round"
