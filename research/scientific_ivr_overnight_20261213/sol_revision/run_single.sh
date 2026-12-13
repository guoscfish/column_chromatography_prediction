#!/usr/bin/env bash
set -euo pipefail
umask 077
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
export SOL="$GPFS/scientific_ivr_overnight_20261213/sol"
export REV="$GPFS/scientific_ivr_overnight_20261213/sol_revision"
export PYTHONPATH="$REV:$SOL:$SHORT/science_execute_release_v2:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$REV/mpl"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mode=${1:?replay, smoke, fit or verify}
if [[ "$mode" == fit ]]; then
  export CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 1)"
fi
exec "$PY" -u "$REV/study.py" "$mode" "${2:-all}"
