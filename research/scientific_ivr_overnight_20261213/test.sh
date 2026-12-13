#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1
PY=${PY:-python3}
M=research.scientific_ivr_overnight_20261213
O=research/scientific_ivr_overnight_20261213
"$PY" -m unittest -v "$M.test_reconcile" "$M.sol.test_analyze" "$M.s1n.test_branch" "$M.coverage.test_design" "$M.coverage.test_results" "$M.repeats.test_repeat"
"$PY" "$O/sol_revision/test_summary.py" -v
"$PY" "$O/verify_offline.py"
