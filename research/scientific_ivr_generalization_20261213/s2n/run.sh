#!/usr/bin/env bash
set -euo pipefail
umask 077
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
G="$GPFS/scientific_ivr_generalization_20261213"
H="$G/s2n"
export PYTHONPATH="$H/release:$G/crossover/release:$GPFS/scientific_ivr_overnight_20261213/s1n/launch:$PYTHONPATH"
export MPLCONFIGDIR="$H/mpl" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
mod=research.scientific_ivr_generalization_20261213.s2n
cd "$H"
case "$1" in
    smoke) shift; exec "$PY" -B -m "$mod.train" smoke "$@" ;;
    gate) exec "$PY" -B -m "$mod.train" gate ;;
    verify) shift; exec "$PY" -B -m "$mod.verify" "$@" ;;
    fit)
        slot=$2; seed=$3; target=$4
        case "$slot" in
            0) gpu=GPU-8e00723b-d322-e0a4-6409-bfadc77bd4d6 ;;
            1) gpu=GPU-ac1a4c81-6e5d-c41e-1394-218af25c9556 ;;
            *) exit 2 ;;
        esac
        [[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$slot")" == "$gpu" ]]
        date -Is
        CUDA_VISIBLE_DEVICES="$gpu" "$PY" -B -m "$mod.train" fit "$slot" "$seed" "$target"
        date -Is ;;
    *) exit 2 ;;
esac
