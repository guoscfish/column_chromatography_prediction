#!/usr/bin/env bash
# Call from the repository root. Only the hash-bound summaries and job logs leave GPFS.
set -euo pipefail
: "${REMOTE_HOST:?set SSH host, pass SSH options as arguments}"
D=$(cd "$(dirname "$0")" && pwd)
O=/1/column_chromatography_prediction/scientific_ivr_overnight_20261213/repeats
mkdir -p "$D/receipts"
ssh "$@" "$REMOTE_HOST" "cd $O/output && find . -type f \\( -name 'run.json' -o -name 'intent.json' -o -name 'result.json' -o -name 'complete.json' -o -path './groups/*/*.json' \\) -print0 | tar --null -cf - -T -" | tar -xf - -C "$D/receipts"
ssh "$@" "$REMOTE_HOST" "cd $O && tar -cf - logs/" | tar -xf - -C "$D"
if [[ -f "$D/receipts/complete.json" ]]; then
  ssh "$@" "$REMOTE_HOST" "python3 - $O/output" <"$D/audit_receipts.py" >"$D/receipts/fit_audit.csv"
  "${PYTHON:-python3}" "$D/analyze.py" | tee "$D/logs/analysis.log"
else
  "${PYTHON:-python3}" "$D/analyze.py" --partial | tee "$D/logs/partial.log"
fi
