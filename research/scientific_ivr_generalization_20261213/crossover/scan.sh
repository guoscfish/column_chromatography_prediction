#!/usr/bin/env bash
# Read only published metadata. Saved snapshots are not overwritten.
set -euo pipefail
cd "$(dirname "$0")"
sshcmd=(ssh -o BatchMode=yes -o ConnectTimeout=12 -o StrictHostKeyChecking=yes
    -o HostKeyAlgorithms=ssh-ed25519
    -o IdentitiesOnly=yes)
data=$(python3 -B -c 'import json;print(json.dumps(json.load(open("origins.json"))))')
case "$1" in
    eias) "${sshcmd[@]}" -- "${EIAS_HOST:?set EIAS_HOST to the verified SSH alias}" "cd /1/column_chromatography_prediction && python3 -B - '$data'" < scan.py ;;
    idt) "${sshcmd[@]}" -- "${IDT_HOST:?set IDT_HOST to the verified SSH alias}" "cd /fw2604697tvh/column_chromatography_prediction && python3 -B - '$data'" < scan.py ;;
    *) exit 2 ;;
esac
