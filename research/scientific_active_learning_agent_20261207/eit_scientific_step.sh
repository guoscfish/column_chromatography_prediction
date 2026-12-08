#!/usr/bin/env bash
set -euo pipefail
umask 077

study=${1:?new GPFS study root}
overlay=${2:?checked continuation source}
frozen=${3:?study source root}
pilot=${4:?pilot source root}
uuid=${5:?confirmed physical GPU UUID}
cutoff=${6:?worker cutoff in Unix seconds}
method=${7:?P1, H1 or A1, lowercase}
seed=${8:?outer seed}
round=${9:?source round}

case "$method" in p1|h1|a1|a1-replay) ;; *) exit 2 ;; esac
case "$seed" in 157|887|2357|6101|12203) ;; *) exit 2 ;; esac
[[ "$round" =~ ^[0-9]$ && "$cutoff" =~ ^[0-9]+$ ]] || exit 2
if [[ "$method" == a1-replay && ( "$seed" != 157 || "$round" != 0 ) ]]; then
    exit 2
fi

output="$study/experiment"
state="$output/n0-continuation/$uuid"
base=$(dirname "$study")
lease="$base/formal_cuda/row4g_b32_20261124/physical_gpu_leases/$uuid/physical-gpu-0.lock"
worker="$overlay/research/scientific_active_learning_agent_20261207/eit_queue.sh"
test -f "$lease"
test -f "$worker"
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 0)" = "$uuid"
mkdir -p "$state"

# This lock serializes the priority request, independently of the physical GPU.
exec 9>"$output/.scientific_step.lock"
flock -n 9
pause="$state/pause_for_scientific_worker"
printf '%s %s %s %s\n' "$$" "$method" "$seed" "$round" >"$pause"
trap 'rm -f -- "$pause"' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

while true; do
    if (( $(date +%s) + 150 >= cutoff )); then
        printf '%s\n' 'Scientific worker reached its deadline while waiting for the physical GPU.' >&2
        exit 3
    fi
    active=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader)
    if flock -n "$lease" true && ! grep -Fq "$uuid," <<<"$active"; then
        break
    fi
    sleep 5
done

seeds=(--seeds "$seed")
if [[ "$method" == a1 || "$method" == a1-replay ]]; then
    seeds=(--seed "$seed")
fi
/bin/bash "$worker" "$study" "$overlay" "$frozen:$pilot" 0 "$uuid" "$cutoff" \
    "$method" --mode advance --round "$round" "${seeds[@]}"
