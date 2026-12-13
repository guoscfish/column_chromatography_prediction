#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
manifest=$(python3 -B -c 'import json,csv;print(json.dumps(list(csv.DictReader(open("replay.csv")))))')
ssh -o BatchMode=yes -o ConnectTimeout=12 -o StrictHostKeyChecking=yes \
    -o HostKeyAlgorithms=ssh-ed25519 \
    -o IdentitiesOnly=yes -- "${IDT_HOST:?set IDT_HOST to the verified SSH alias}" \
    "cd /fw2604697tvh/column_chromatography_prediction && python3 -B - '$manifest'" < idt_check.py
