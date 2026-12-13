#!/usr/bin/env bash
set -euo pipefail
umask 077
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
D="$GPFS/scientific_ivr_generalization_20261213/proposal_repeats"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$D/mpl"
export PYTHONPATH="$D:$GPFS/scientific_ivr_overnight_20261213/repeats:$PYTHONPATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
if [[ "${1:-}" == fit ]]; then
  [[ "${2:-}" =~ ^(157|887|2357|6101|12203)$ && "${3:-}" =~ ^[01]$ ]]
  export CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$3")"
fi
cd "$D"
exec "$PY" -B -u -m worker "$@"
