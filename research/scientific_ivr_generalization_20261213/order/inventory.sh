#!/usr/bin/env bash
# List identity metadata paths only. No prediction or label arrays enter the search.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$GPFS"
find . \( -path './environment' -o -path './wheels' -o -path './worktree' -o -path './scientific_ivr_generalization_20261213/order' \) -prune -o \
  -type f \( -name fit_receipt.json -o -name fit_audit.json \) -print | LC_ALL=C sort > "$H/inventory.txt"
wc -l "$H/inventory.txt"
