#!/usr/bin/env bash
set -euo pipefail

base=${1:?IDT project root}
run=${2:?IDT run root}
python=${3:?IDT Python executable}
module=studies.active_learning.numerical_al_v5_comprehensive_20261209
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
publish="$run/publish"
mkdir -p "$publish"
exec 8>"$publish/collector.lock"
flock -n 8
cd "$base/worktree"

collect() {
    local phase=$1 out=$2
    case "$phase" in
        fixed_reference_full)
            merged="$run/merged_fixed_reference_full"
            if [[ ! -s "$merged/merge_receipt.json" ]]; then
                "$python" -m "$module.merge_fixed_reference_shards" merge --mode full \
                    --shard "$run/fixed_first/fixed_reference_full" \
                    --shard "$run/fixed_second/fixed_reference_full" \
                    --parity "$run/fixed_first/hardware/hardware_parity.json" \
                    --parity "$run/fixed_second/hardware/hardware_parity.json" \
                    --parity-source "$base/llm_numerical_overnight_20261205/task_d" --output "$merged"
            fi
            "$python" -m "$module.analyze_fixed_reference" --run "$merged" --output "$out"
            cp "$merged/merge_receipt.json" "$out/idt_merge_receipt.json"
            cp "$merged/per_round.csv" "$out/idt_per_round.csv"
            cp "$merged/complete.json" "$out/idt_complete.json"
            ;;
        fusion_core|fusion_fl)
            source="$run/fusion/representation/$phase"
            "$python" -m "$module.summarize_runs" --rounds "$source/rounds" --baseline latent_facility \
                --thresholds 0.60 0.55 0.50 0.45 --output "$out"
            "$python" -m "$module.summarize_geometry" --rounds "$source/rounds" --output "$out"
            cp "$source/complete.json" "$out/idt_complete.json"
            cp "$source/contract.json" "$out/idt_contract.json"
            ;;
    esac
}

finish_if_ready() {
    local name=$1 terminal temporary manifest
    shift
    if [[ -d "$publish/$name" ]]; then return; fi
    for terminal in "$@"; do
        if [[ ! -s "$terminal" ]]; then return; fi
    done
    temporary=$(mktemp -d "$publish/.$name.XXXXXX")
    manifest=$(mktemp "$publish/.$name.manifest.XXXXXX")
    bash -e -c 'collect "$1" "$2"' _ "$name" "$temporary" >> "$publish/$name.log" 2>&1
    (cd "$temporary"; find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$manifest"
    mv "$manifest" "$temporary/manifest.sha256"
    (cd "$temporary"; sha256sum -c manifest.sha256 >/dev/null)
    mv "$temporary" "$publish/$name"
    date -Is
    printf 'Sealed IDT export %s\n' "$name"
}

export base run module python
export -f collect
while :; do
    finish_if_ready fixed_reference_full "$run/fixed_first/fixed_reference_full/complete.json" \
        "$run/fixed_second/fixed_reference_full/complete.json"
    for phase in fusion_core fusion_fl; do
        finish_if_ready "$phase" "$run/fusion/representation/$phase/complete.json"
    done
    if [[ -s "$publish/fixed_reference_full/manifest.sha256" && -s "$publish/fusion_core/manifest.sha256" &&
          -s "$publish/fusion_fl/manifest.sha256" ]]; then
        break
    fi
    sleep 60
done
