#!/usr/bin/env bash
# Read only published metadata. Saved snapshots are not overwritten.
set -euo pipefail
cd "$(dirname "$0")"
sshcmd=(ssh -o BatchMode=yes -o ConnectTimeout=12 -o StrictHostKeyChecking=yes
    -o HostKeyAlgorithms=ssh-ed25519
    -o IdentitiesOnly=yes)
data=$(python3 -B -c 'import json;print(json.dumps({"rows":[{k:r[k] for k in ("seed","labeled_ids_hash","pool_ids_hash","checkpoint_sha256","fit_receipt_sha256")} for r in json.load(open("../crossover/verified.json"))["rows"]]}))')
case "$1" in
    eias) "${sshcmd[@]}" -- "${EIAS_HOST:?set EIAS_HOST to the verified SSH alias}" "cd /1/column_chromatography_prediction && python3 -B - '$data'" < scan.py ;;
    idt) "${sshcmd[@]}" -- "${IDT_HOST:?set IDT_HOST to the verified SSH alias}" "cd /fw2604697tvh/column_chromatography_prediction && python3 -B - '$data'" < scan.py ;;
    *) exit 2 ;;
esac
