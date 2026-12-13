#!/usr/bin/env bash
set -euo pipefail
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
G="$GPFS/scientific_ivr_generalization_20261213"
export PYTHONPATH="$G/crossover/release:$GPFS/scientific_ivr_overnight_20261213/s1n/launch:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$G/crossover_repeats/mpl"
"$PY" -B -
