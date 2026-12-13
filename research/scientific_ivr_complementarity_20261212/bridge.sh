#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
slot=${1:?physical slot}
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$slot")
lease="$FORMAL/physical_gpu_leases/$uuid"
mkdir -p "$lease"
shopt -s nullglob
locks=("$lease"/physical-gpu-*.lock)
if (( ${#locks[@]} == 0 )); then
  ( set -C; : > "$lease/physical-gpu-$slot.lock" )
fi
locks=("$lease"/physical-gpu-*.lock)
[[ ${#locks[@]} == 1 && ${locks[0]} == "$lease/physical-gpu-$slot.lock" ]]
export CUDA_VISIBLE_DEVICES=$uuid
date -Is
"$PY" -m research.scientific_active_learning_agent_20261207.track_b_purellm.hardware --source "$SOURCE" --lease-root "$lease" --output "$R/parity/$uuid" --gpu "$slot"
date -Is
