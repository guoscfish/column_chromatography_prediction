#!/usr/bin/env bash
set -euo pipefail
umask 077
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
D="$GPFS/scientific_ivr_generalization_20261213/proposal_repeats"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$D/mpl"
export PYTHONPATH="$D:$GPFS/scientific_ivr_overnight_20261213/repeats:$PYTHONPATH"
cd "$D"
exec "$PY" -B -u -m cache_smoke
