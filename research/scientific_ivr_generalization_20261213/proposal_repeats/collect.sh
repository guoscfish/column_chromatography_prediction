#!/usr/bin/env bash
# Only public numeric receipts and local logs are retrieved.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
remote=/1/column_chromatography_prediction/scientific_ivr_generalization_20261213/proposal_repeats
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes \
    -o HostKeyAlgorithms=ssh-ed25519 \
    ${EIAS_KEY:+-i "$EIAS_KEY"} -o IdentitiesOnly=yes \
    ${EIAS_PORT:+-p "$EIAS_PORT"} -- "${EIAS_HOST:?set EIAS_HOST to the verified SSH alias}" \
    "cd $remote && flock -n .worker.lock tar -cf - evidence logs/*.log" | tar -xf -
python3 -B analysis.py
