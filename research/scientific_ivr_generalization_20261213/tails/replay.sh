#!/usr/bin/env bash
set -euo pipefail
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$GPFS/scientific_ivr_generalization_20261213/tails/mpl" PYTHONPATH="$R/mechanism:$PYTHONPATH"
exec "$PY" -B -u "$GPFS/scientific_ivr_generalization_20261213/tails/audit_first.py" "$1"
