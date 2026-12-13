#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
export MPLCONFIGDIR="$D/mpl"
date -Is
case "${1:?mode}" in
    smoke) CUDA_VISIBLE_DEVICES="" "$PY" "$D/run.py" "$1" ;;
    verify) CUDA_VISIBLE_DEVICES="" "$PY" "$D/evaluate.py" ;;
    pilot|continue)
        uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 0)
        [[ "$uuid" == GPU-8e00723b-d322-e0a4-6409-bfadc77bd4d6 ]]
        CUDA_VISIBLE_DEVICES="$uuid" "$PY" "$D/run.py" "$1" ;;
    *) exit 1 ;;
esac
date -Is
