#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=GPU-8e00723b-d322-e0a4-6409-bfadc77bd4d6
date -Is
"$PY" -B -m "$M.train"
date -Is
