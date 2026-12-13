#!/usr/bin/env bash
set -euo pipefail
umask 077
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
H="$GPFS/scientific_ivr_generalization_20261213/crossover_repeats"
export PYTHONPATH="$H/release:$GPFS/scientific_ivr_overnight_20261213/repeats:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$H/mpl"
cd "$H"
tmp=$(mktemp .pilot.XXXXXX)
trap 'rm -f "$tmp"' EXIT
"$PY" -B -m research.scientific_ivr_generalization_20261213.crossover_repeats.verify --pilot > "$tmp"
"$PY" -B -c 'import sys,json; a=json.load(open(sys.argv[1])); assert a["status"]=="PASS" and len(a["rows"])==12 and a["cache_replays"]==8' "$tmp"
test ! -e output/pilot.json
mv "$tmp" output/pilot.json
echo "$(date -Is) PILOT PASS 157"
