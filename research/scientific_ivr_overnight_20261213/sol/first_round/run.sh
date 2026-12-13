#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Pipe only aggregate records to the local checker. No staging on GPFS.
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes \
  -o HostKeyAlgorithms=ssh-ed25519 \
  ${EIAS_KEY:+-i "$EIAS_KEY"} -o IdentitiesOnly=yes \
  ${EIAS_PORT:+-p "$EIAS_PORT"} -- "${EIAS_HOST:?set EIAS_HOST to the verified SSH alias}" '
  set -e
  source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
  export SOL=$GPFS/scientific_ivr_overnight_20261213/sol
  export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export PYTHONPATH=$R/mechanism/research/scientific_ivr_complementarity_20261212/mechanism:$R/mechanism:$PYTHONPATH
  "$PY" -u -
' < extract_first.py | python3 -B verify.py --receive
