#!/usr/bin/env bash
# Each independent fit must release its CUDA context before the next lease.
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" == fit && "${2:-all}" == all ]]; then
  for seed in 157 887 2357 6101 12203; do
    bash run_single.sh fit "$seed"
  done
else
  exec bash run_single.sh "$@"
fi
