#!/usr/bin/env bash
# Recover only hashes, scalar scores, cost and audit records from EIAS.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes \
  -o HostKeyAlgorithms=ssh-ed25519 \
  ${EIAS_KEY:+-i "$EIAS_KEY"} -o IdentitiesOnly=yes \
  ${EIAS_PORT:+-p "$EIAS_PORT"} -- "${EIAS_HOST:?set EIAS_HOST to the verified SSH alias}" '
  set -e
  cd /1/column_chromatography_prediction/scientific_ivr_overnight_20261213/sol_revision
  tar -cf - evidence/seed_*.json *.log
' | tar -xf -
python3 -B summarize.py
python3 -B test_summary.py -v
