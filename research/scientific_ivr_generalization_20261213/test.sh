#!/usr/bin/env bash
# Local, offline: no provider client, model fitting or label store.
set -euo pipefail
top=$(cd "$(dirname "$0")/../.." && pwd)
d="$top/research/scientific_ivr_generalization_20261213"
export PYTHONPATH="$top${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
py="${PY:-python3}"
(cd "$d" && "$py" -B -m unittest -v test_headroom)
(cd "$top" && "$py" -B -m unittest -v research.scientific_ivr_generalization_20261213.s2n.test_guard)
for part in order strata crossover crossover_repeats kernel kernel_curve proposals proposal_repeats; do
    echo "Test suite $part"
    (cd "$d/$part" && "$py" -B -m unittest discover -v -p 'test_*.py')
done
"$py" -B "$d/strata/verify_report.py"
"$py" -B "$d/proposal_repeats/verify_report.py" --strict
(cd "$d/proposals" && shasum -a 256 -c logs/code_hashes.txt)
"$py" -B "$d/verify.py"
