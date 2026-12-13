#!/usr/bin/env bash
set -euo pipefail
umask 077
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
H="$GPFS/scientific_ivr_generalization_20261213/crossover"
export PYTHONPATH="$H/release:$GPFS/scientific_ivr_overnight_20261213/s1n/launch:$PYTHONPATH"
export MPLCONFIGDIR="$H/mpl" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
mod=research.scientific_ivr_generalization_20261213.crossover
cd "$H"
case "$1" in
    smoke) exec "$PY" -B -m "$mod.train" ;;
    verify) exec "$PY" -B -m "$mod.verify" ;;
    fit)
        slot=$2
        shift 2
        case "$slot" in
            0) gpu=GPU-8e00723b-d322-e0a4-6409-bfadc77bd4d6 ;;
            1) gpu=GPU-ac1a4c81-6e5d-c41e-1394-218af25c9556 ;;
            *) exit 2 ;;
        esac
        [[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$slot")" == "$gpu" ]]
        for seed in "$@"; do
            date -Is
            [[ "$seed" == 157 || -s results/pilot.json ]]
            if [[ ! -s "results/receipts/seed_${seed}_L429.json" ]]; then
                CUDA_VISIBLE_DEVICES="$gpu" "$PY" -B -m "$mod.train" --fit "$seed" --slot "$slot"
            fi
            if [[ "$seed" == 157 ]]; then
                "$PY" -B -m "$mod.verify" --pilot
            fi
            date -Is
        done ;;
    *) exit 2 ;;
esac
