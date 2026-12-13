#!/usr/bin/env bash
# No checkpoints, predictions, row labels or secrets are transferred.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
h=/1/column_chromatography_prediction/scientific_ivr_generalization_20261213/order
remote=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=yes
    -o HostKeyAlgorithms=ssh-ed25519
    -o IdentitiesOnly=yes -- "${EIAS_HOST:?set EIAS_HOST to the verified SSH alias}")
tmp=$(mktemp "$here/.verify.XXXXXX")
trap 'rm -f "$tmp"' EXIT
"${remote[@]}" "cd $h && grep -q ^LEASE_SECONDS train_01.log && bash release/research/scientific_ivr_generalization_20261213/order/verify.sh" > "$tmp"
python3 -B -c 'import sys,json; x=json.load(open(sys.argv[1])); assert x["status"]=="PASS" and len(x["results"])==5' "$tmp"
"${remote[@]}" "cd $h && tar cf - replay.csv dedup.json resolved.json replay.log resolve.log replay_confirm.log train_01.log training/{contract,pilot}.json training/seed_*/*/{intent,result}.json" | tar xf -
mv "$tmp" verified.json
python3 -B summarize.py
