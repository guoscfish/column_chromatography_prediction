#!/usr/bin/env bash
set -euo pipefail

side=${1:?idt or eias}
base=${2:?project root}
run=${3:?experiment root}
python=${4:?qualified Python executable}
shift 4

module=studies.active_learning.numerical_al_v5_comprehensive_20261209
parity_source="$base/llm_numerical_overnight_20261205/task_d"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
cd "$base/worktree"

scratch=
trap 'if [[ -n "$scratch" ]]; then rm -rf -- "$scratch"; fi' EXIT

wait_for() {
    local receipt
    for receipt in "$@"; do
        while [[ ! -s "$receipt" ]]; do sleep 60; done
    done
}

publish_idt() {
    local raw="$run/dispatch_42042" publish="$run/publish" seed shard list parity
    local staged verified target
    local seeds=(157 887 12203) merge=()
    local candidates=("$run/fixed_first/hardware/hardware_parity.json"
        "$run/fixed_second/hardware/hardware_parity.json" "$run/fusion/hardware/hardware_parity.json" "$@")

    mkdir -p "$publish"
    exec 8>"$publish/c2-reassigned.lock"
    flock -n 8
    target="$publish/c2_idt"
    if [[ -d "$target" ]]; then
        test -s "$target/idt_complete.json"
        (cd "$target"; sha256sum -c manifest.sha256 >/dev/null)
        return
    fi

    for seed in "${seeds[@]}"; do wait_for "$raw/c2_$seed/complete.json"; done
    scratch=$(mktemp -d "$publish/.c2-idt.XXXXXX")
    staged="$scratch/bundle"
    verified="$scratch/verified"
    list="$scratch/files.txt"
    for seed in "${seeds[@]}"; do
        shard="$raw/c2_$seed"
        mkdir -p "$staged/shards/c2_$seed"
        "$python" -m "$module.merge_fixed_reference_shards" file-list --mode full --shard "$shard" > "$list"
        tar -C "$shard" --no-recursion -cf - -T "$list" | tar -C "$staged/shards/c2_$seed" -xf -
        merge+=(--shard "$staged/shards/c2_$seed" --expect-seed "$seed")
    done
    for parity in "${candidates[@]}"; do
        if [[ -s "$parity" ]]; then merge+=(--parity "$parity"); fi
    done

    "$python" -m "$module.merge_fixed_reference_shards" merge --mode full "${merge[@]}" \
        --parity-source "$parity_source" --output "$verified"
    cp -r "$verified/provenance/parity" "$staged/parity"
    cp "$verified/merge_receipt.json" "$staged/idt_merge_receipt.json"
    cp "$verified/complete.json" "$staged/idt_complete.json"
    (
        cd "$staged"
        find . -type f ! -name manifest.sha256 -print0 | sort -z | xargs -0 sha256sum > manifest.sha256
        sha256sum -c manifest.sha256 >/dev/null
    )
    mv -T "$staged" "$target"
    printf '%s Published verified C2 IDT seeds 157, 887, 12203\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')"
}

collect_eias() {
    local incoming="$run/metrics/rebalance_incoming/c2_idt" final="$run/metrics/final"
    local raw="$run/dispatch_20261210" target seed parity
    local merge=()

    mkdir -p "$final"
    exec 8>"$final/c2-reassigned.lock"
    flock -n 8
    target="$final/fixed_reference_full"
    if [[ -s "$target/idt_merge_receipt.json" && -s "$target/idt_complete.json" ]]; then
        date '+%Y-%m-%dT%H:%M:%S%z' > "$final/fixed_reference_full.finished"
        return
    fi
    test ! -e "$target"
    wait_for "$incoming.finished" "$incoming/idt_complete.json" \
        "$raw/c2_6101/complete.json" "$raw/c2_2357/complete.json"
    (cd "$incoming"; sha256sum -c manifest.sha256 >/dev/null)

    for seed in 157 887 12203; do merge+=(--shard "$incoming/shards/c2_$seed"); done
    for seed in 6101 2357; do merge+=(--shard "$raw/c2_$seed"); done
    for parity in "$incoming"/parity/GPU-*/hardware_parity.json; do
        test -s "$parity"
        merge+=(--parity "$parity")
    done
    merge+=(--parity "$run/hardware/GPU-5f7ff664-939c-b7c4-c3a7-21ffd14ac07f/hardware_parity.json"
        --parity "$base/scientific_active_learning_agent_20261207/experiment/hardware/GPU-0e1e1de5-432b-d649-2272-2e526ce6b2b4/hardware_parity.json")

    scratch=$(mktemp -d "$final/.c2-eias.XXXXXX")
    "$python" -m "$module.merge_fixed_reference_shards" merge --mode full "${merge[@]}" \
        --parity-source "$parity_source" --output "$scratch/verified"
    "$python" -m "$module.analyze_fixed_reference" --run "$scratch/verified" --output "$scratch/report"
    cp "$scratch/verified/merge_receipt.json" "$scratch/report/idt_merge_receipt.json"
    cp "$scratch/verified/per_round.csv" "$scratch/report/idt_per_round.csv"
    cp "$scratch/verified/complete.json" "$scratch/report/idt_complete.json"
    mv -T "$scratch/report" "$target"
    date '+%Y-%m-%dT%H:%M:%S%z' > "$final/fixed_reference_full.finished"
    printf 'Published verified five-seed C2 analysis\n'
}

case "$side" in
    idt) publish_idt "$@" ;;
    eias) collect_eias ;;
    *) printf 'Expected idt or eias, got %s\n' "$side" >&2; exit 2 ;;
esac
