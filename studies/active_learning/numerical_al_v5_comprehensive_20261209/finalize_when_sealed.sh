#!/usr/bin/env bash
set -euo pipefail

# Collect on GPFS once the corresponding formal workers seal complete cohorts.
base=${1:?GPFS project root}
root="$base/numerical_al_v5_comprehensive_20261209"
python="$base/environment/venv/bin/python"
module=studies.active_learning.numerical_al_v5_comprehensive_20261209
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
a="$root/card_42058"
b="$root/card_42111"
out="$root/metrics/final"
mkdir -p "$out"
exec 8>"$out/collector.lock"
flock -n 8
cd "$base/worktree"

summary() {
    "$python" -m "$module.summarize_runs" --thresholds 0.60 0.55 0.50 0.45 "$@"
}

geometry() {
    "$python" -m "$module.summarize_geometry" "$@"
}

collect() {
    local name=$1
    case "$name" in
        residual)
            summary --rounds "$a/residual/rounds" --baseline R0 --output "$out/$name"
            geometry --rounds "$a/residual/rounds" --output "$out/$name"
            ;;
        hybrid)
            summary --rounds "$b/hybrid/rounds" --rounds "$b/committee_and_representation/hybrid/rounds" \
                --baseline hybrid_k3 --output "$out/$name"
            geometry --rounds "$b/hybrid/rounds" --output "$out/$name/new"
            geometry --rounds "$b/committee_and_representation/hybrid/rounds" --output "$out/$name/control"
            ;;
        ensemble_early|ensemble_middle)
            summary --rounds "$b/committee_and_representation/$name/rounds" --baseline ensemble_ivr_k3 \
                --output "$out/$name"
            geometry --rounds "$b/committee_and_representation/$name/rounds" --output "$out/$name"
            ;;
        fusion_core|fusion_fl)
            summary --rounds "$a/committee_and_representation/$name/rounds" --baseline latent_facility \
                --output "$out/$name"
            geometry --rounds "$a/committee_and_representation/$name/rounds" --output "$out/$name"
            ;;
        fixed_reference_late|fixed_reference_full)
            "$python" -m "$module.analyze_fixed_reference" --run "$a/$name" --output "$out/$name"
            ;;
    esac
}

finish_if_ready() {
    local name=$1 terminal
    shift
    if [[ -f "$out/$name.finished" || -f "$out/$name.failed" ]]; then return; fi
    for terminal in "$@"; do
        if [[ ! -s "$terminal" ]]; then return; fi
    done
    bash -e -c 'collect "$1"' _ "$name" \
        >> "$out/$name.log" 2>&1 && date -Is > "$out/$name.finished" || date -Is > "$out/$name.failed"
}

export a b out python module
export -f summary geometry collect
while :; do
    finish_if_ready residual "$a/residual/trajectory_complete.json"
    finish_if_ready hybrid "$b/hybrid/complete.json" "$b/committee_and_representation/hybrid/complete.json"
    for phase in ensemble_early ensemble_middle; do
        finish_if_ready "$phase" "$b/committee_and_representation/$phase/complete.json"
    done
    for phase in fusion_core fusion_fl; do
        finish_if_ready "$phase" "$a/committee_and_representation/$phase/complete.json"
    done
    for phase in fixed_reference_late fixed_reference_full; do
        finish_if_ready "$phase" "$a/$phase/complete.json"
    done
    count=$(find "$out" -maxdepth 1 \( -name "*.finished" -o -name "*.failed" \) | wc -l)
    if (( count >= 8 )); then break; fi
    sleep 60
done
