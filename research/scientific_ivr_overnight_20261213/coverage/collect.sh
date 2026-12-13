#!/usr/bin/env bash
set -euo pipefail
# Only read sealed aggregate receipts and the training log. Predictions remain on EIAS.
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
h=/1/column_chromatography_prediction/scientific_ivr_overnight_20261213/coverage
remote=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=yes
    -o HostKeyAlgorithms=ssh-ed25519
    -o IdentitiesOnly=yes -- "${EIAS_HOST:?set EIAS_HOST to the verified SSH alias}")
tmp=$(mktemp "$here/.verify.XXXXXX")
trap 'rm -f "$tmp"' EXIT
"${remote[@]}" "cd $h && bash release/research/scientific_ivr_overnight_20261213/coverage/verify.sh" > "$tmp"
python3 -c 'import sys,json; x=json.load(open(sys.argv[1])); assert x["status"]=="PASS" and len(x["results"])==5' "$tmp"
"${remote[@]}" "cd $h && grep -q ^LEASE_SECONDS train_01.log && tar cf - train_01.log training/{contract,pilot}.json training/seed_*/[SN]/{intent,result}.json" | tar xf -
mv "$tmp" verified.json
python3 -B summarize.py
