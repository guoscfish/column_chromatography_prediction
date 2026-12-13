#!/usr/bin/env bash
# Retrieve only aggregate summaries, hash receipts and progress logs after GPFS verification.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
target=${1:?use kernel or kernel_curve}
shift
case "$target" in
    kernel) script=analysis.py ; tests="test_design test_analysis" ;;
    kernel_curve) script=summarize.py ; tests=test_curve ;;
    *) exit 1 ;;
esac
cd "$D/../$target"
: "${REMOTE_HOST:?set REMOTE_HOST to an authorized EIAS host or alias}"
O=/1/column_chromatography_prediction/scientific_ivr_generalization_20261213/"$target"
ssh "$@" "$REMOTE_HOST" "cd $O && test -f verified.json && find training -type f \\( -name 'result.json' -o -name 'intent.json' -o -name 'pilot.json' -o -path 'training/contract.json' -o -path 'training/complete.json' \\) -print0 | tar --null -cf - -T - verified.json admission.json logs/" | tar -xf -
"${PYTHON:-python3}" -B "$script" | tee logs/analysis.log
"${PYTHON:-python3}" -B -m unittest -v $tests 2>&1 | tee logs/tests.log
