#!/usr/bin/env bash
# CPU only. The EIAS directory must contain the matching study release.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
remote=/1/column_chromatography_prediction/scientific_ivr_generalization_20261213/strata
connection=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes
  -o HostKeyAlgorithms=ssh-ed25519
  ${EIAS_KEY:+-i "$EIAS_KEY"} -o IdentitiesOnly=yes
  ${EIAS_PORT:+-p "$EIAS_PORT"} -- "${EIAS_HOST:?set EIAS_HOST to the verified SSH alias}")
"${connection[@]}" "set -eo pipefail; cd $remote; bash run.sh 2>&1 | tee audit.log" \
  < ../../scientific_ivr_overnight_20261213/s1n/tables/curves.csv
"${connection[@]}" "cd $remote && tar -cf - aggregate audit.log" | tar -xf -
python3 -B summarize.py
