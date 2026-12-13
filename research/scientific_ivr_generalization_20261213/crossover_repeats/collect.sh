#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
h=/1/column_chromatography_prediction/scientific_ivr_generalization_20261213/crossover_repeats
remote=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=yes
    -o HostKeyAlgorithms=ssh-ed25519
    -o IdentitiesOnly=yes -- "${EIAS_HOST:?set EIAS_HOST to the verified SSH alias}")
tmp=$(mktemp .verify.XXXXXX)
trap 'rm -f "$tmp"' EXIT
"${remote[@]}" "cd $h && bash release/research/scientific_ivr_generalization_20261213/crossover_repeats/run.sh verify" > "$tmp"
python3 -B -c 'import sys,json; x=json.load(open(sys.argv[1])); assert x["status"]=="PASS" and x["cache_replays"]==40 and len(x["rows"])==60' "$tmp"
"${remote[@]}" "cd $h && tar cf - lane*.log logs output/{run.json,controls.json,groups,pilot.json} output/fits/L*/seed_*/*/member_*/{intent,result}.json" | tar xf -
mv "$tmp" verified.json
python3 -B analyze.py
