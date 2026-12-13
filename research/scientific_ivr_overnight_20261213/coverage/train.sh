#!/usr/bin/env bash
set -euo pipefail
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
H="$GPFS/scientific_ivr_overnight_20261213/coverage"
export CUDA_VISIBLE_DEVICES=GPU-ac1a4c81-6e5d-c41e-1394-218af25c9556 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$H/release:$PYTHONPATH" MPLCONFIGDIR="$H/mpl"
date -Is
"$PY" -m research.scientific_ivr_overnight_20261213.coverage.train
date -Is
