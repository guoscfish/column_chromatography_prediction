#!/usr/bin/env bash
# In an existing EIAS deployment. This only admits existing rows/banks and publishes CPU decisions.
set -euo pipefail
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
H="$GPFS/scientific_ivr_overnight_20261213/coverage"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$H/release:$PYTHONPATH" MPLCONFIGDIR="$H/mpl"
"$PY" -m research.scientific_ivr_overnight_20261213.coverage.replay
