#!/usr/bin/env bash
# Execute via stdin. No study files on EIAS are changed.
set -euo pipefail
cd "$(dirname "$0")"
remote=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=yes
    -o HostKeyAlgorithms=ssh-ed25519
    -o IdentitiesOnly=yes -- "${EIAS_HOST:?set EIAS_HOST to the verified SSH alias}")
budget=${1:-397}
[[ $budget == 365 || $budget == 397 ]] || exit 2
"${remote[@]}" "$(cat describe.sh) $budget" < describe.py
