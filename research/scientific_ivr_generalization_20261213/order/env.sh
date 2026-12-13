#!/usr/bin/env bash
set -euo pipefail
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
H="$GPFS/scientific_ivr_generalization_20261213/order"
C="$GPFS/scientific_ivr_overnight_20261213/coverage"
M=research.scientific_ivr_generalization_20261213.order
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$H/release:$C/release:$PYTHONPATH" MPLCONFIGDIR="$H/mpl"
