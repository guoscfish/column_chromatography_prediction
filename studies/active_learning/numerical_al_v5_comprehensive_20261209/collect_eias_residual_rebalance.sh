#!/usr/bin/env bash
set -euo pipefail

base=${1:?EIAS project root}
root="$base/numerical_al_v5_comprehensive_20261209"
python="$base/environment/venv/bin/python"
module=studies.active_learning.numerical_al_v5_comprehensive_20261209.merge_residual_shards
uuid=GPU-5f7ff664-939c-b7c4-c3a7-21ffd14ac07f
input="$root/metrics/rebalance_incoming"
output="$root/metrics/final"
continued="$input/residual_eias"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$input" "$output"
exec 8>"$input/collector.lock"
flock -n 8
cd "$base/worktree"

while [[ ! -s "$root/card_42058/residual/trajectory_subset_complete.json" ]]; do sleep 60; done
if [[ ! -s "$continued/report.json" ]]; then
    scratch=$(mktemp -d "$input/.continued.XXXXXX")
    "$python" -m "$module" audit --mode continued --root "$root/card_42058/residual" \
        --parity "$root/hardware/$uuid/hardware_parity.json" --output "$scratch/report" \
        --parity-source "$base/llm_numerical_overnight_20261205/task_d"
    mv -T "$scratch/report" "$continued"
    rmdir "$scratch"
fi

for seed in 6101 12203; do
    while [[ ! -s "$input/residual_$seed.finished" ]]; do sleep 60; done
    (cd "$input/residual_$seed"; sha256sum -c manifest.sha256 >/dev/null)
done
if [[ ! -s "$output/residual/merge_receipt.json" ]]; then
    scratch=$(mktemp -d "$output/.residual.XXXXXX")
    "$python" -m "$module" combine --report "$continued" --report "$input/residual_6101" \
        --report "$input/residual_12203" --output "$scratch/report"
    mv -T "$scratch/report" "$output/residual"
    rmdir "$scratch"
fi
date -Is > "$output/residual.finished"
