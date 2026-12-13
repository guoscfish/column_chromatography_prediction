#!/usr/bin/env bash
# Copy only aggregate receipts, runtime logs and code bindings. Private data stay on GPFS.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
R=/1/column_chromatography_prediction/scientific_ivr_complementarity_20261212
connect=(ssh -o ServerAliveInterval=15 -o ServerAliveCountMax=5 -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -o HostKeyAlgorithms=ssh-ed25519 -o IdentitiesOnly=yes -- "${EIAS_HOST:?set EIAS_HOST to the verified SSH alias}")
mkdir -p "$D/evidence"
cd "$D/evidence"
"${connect[@]}" "cd $R && find logs parity switch revision -type f \\( -path 'logs/*.log' -o -name seed_parity.json -o -name hardware_parity.json -o -name qualification_contract.json -o -path 'switch/contracts/*.json' -o -path 'switch/intents/*.json' -o -path 'switch/receipts/*.json' -o -name result.json -o -name intent.json -o -path 'revision/L*/seed_*/contract.json' \\) -print0 | tar czf - --null -T -" | tar xzf -
"${connect[@]}" "source $R/env.sh; CUDA_VISIBLE_DEVICES='' \"\$PY\" -m research.scientific_ivr_complementarity_20261212.switch_verify ${1:-}" > switch_verified.tmp
mv switch_verified.tmp switch_verified.json
"${connect[@]}" "source $R/env.sh; CUDA_VISIBLE_DEVICES='' \"\$PY\" -m research.scientific_ivr_complementarity_20261212.revision_verify" > revision_verified.tmp
mv revision_verified.tmp revision_verified.json
