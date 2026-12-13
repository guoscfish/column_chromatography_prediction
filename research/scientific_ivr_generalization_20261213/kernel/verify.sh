#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
export MPLCONFIGDIR="$D/mpl" CUDA_VISIBLE_DEVICES=""
date -Is
"$PY" "$D/verify.py" "$@"
date -Is
