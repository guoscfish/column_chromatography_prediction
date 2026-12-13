#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$PY" -B -m "$M.verify" "$@"
