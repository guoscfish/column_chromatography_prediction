#!/usr/bin/env bash
# EIAS, replays the signed node table on stdin. No model inference or training.
set -euo pipefail
umask 077
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
export STRATA="$GPFS/scientific_ivr_generalization_20261213/strata"
export PYTHONPATH="$R/mechanism:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$STRATA/mpl"
exec "$PY" -B -u "$STRATA/audit.py" "$@"
