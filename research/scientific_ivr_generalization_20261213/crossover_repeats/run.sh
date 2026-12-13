#!/usr/bin/env bash
set -euo pipefail
umask 077
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
H="$GPFS/scientific_ivr_generalization_20261213/crossover_repeats"
export PYTHONPATH="$H/release:$GPFS/scientific_ivr_overnight_20261213/repeats:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$H/mpl"
M=research.scientific_ivr_generalization_20261213.crossover_repeats
cd "$H"
case "$1" in
    fit)
        export CUDA_VISIBLE_DEVICES=GPU-8e00723b-d322-e0a4-6409-bfadc77bd4d6
        [[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 0)" == "$CUDA_VISIBLE_DEVICES" ]]
        exec "$PY" -B -u -m "$M.worker" "$@" ;;
    smoke|check) exec "$PY" -B -u -m "$M.worker" "$@" ;;
    verify) exec "$PY" -B -u -m "$M.verify" ;;
    *) exit 2 ;;
esac
