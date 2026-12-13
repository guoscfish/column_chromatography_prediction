#!/usr/bin/env bash
# Offline only. All receipt checks run before any manuscript tables are used.
set -euo pipefail
D=research/scientific_ivr_complementarity_20261212
P=${ANALYSIS_PYTHON:-"$HOME/miniforge3/envs/fish/bin/python"}
export PYTHONDONTWRITEBYTECODE=1
"$P" "$D/inventory.py"
"$P" "$D/curves.py"
"$P" "$D/plot_curves.py"
"$P" "$D/cost.py"
"${REVISION_PYTHON:-$HOME/miniforge3/bin/python}" "$D/revision_analysis.py" > "$D/logs/revision_analysis.log"
"$P" "$D/test_curves.py" -v
"$P" "$D/revision_analysis_test.py"
"$P" -m research.scientific_ivr_complementarity_20261212.switch_test -v
"$P" -m unittest research.scientific_ivr_complementarity_20261212.mechanism.test_mechanism -v
"$P" "$D/mechanism/analyze.py"
"$P" "$D/mechanism/plot.py"
