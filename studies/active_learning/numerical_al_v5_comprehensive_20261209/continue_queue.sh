#!/usr/bin/env bash
set -euo pipefail

# Launch in the same EIT container as the predecessor with the frozen PYTHONPATH.
base=${1:?GPFS repository root}
release=${2:?SHA-bound V5 source release}
card=${3:?V5 card run root}
lease=${4:?existing physical GPU UUID lease file}
parity=${5:?five-seed hardware parity receipt}
profile=${6:?queue profile}
predecessor=${7:?local predecessor PID receipt}

formal="$base/formal_cuda/row4g_b32_20261124"
module=studies.active_learning.numerical_al_v5_comprehensive_20261209
python="$base/environment/venv/bin/python"
stage="$base/numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card"
archive="$base/numerical_al_v3_long_horizon_20261129/trajectories_a100"
night="$base/llm_numerical_overnight_20261205"
authorization="$release/studies/active_learning/numerical_al_v3_long_horizon_20261129/reports/evidence/extension_authorization.json"
device=(--gpu 0 --lease-file "$lease" --hardware-parity "$parity" --parity-source "$night/task_d")
common=(--v3 "$archive" --stage-a "$stage" --anchor-root "$formal/trajectories" "${device[@]}")

cd "$base/worktree"
read -r parent < "$predecessor"
while [[ -r "/proc/$parent/status" ]] &&
    ! awk '$1=="State:" { exit ($2=="Z" ? 0 : 1) }' "/proc/$parent/status"; do
    sleep 15
done
exec 8>"$card/continuation.lock"
flock -n 8

run_job() {
    local name=$1 code
    shift
    printf '%s\t%s\tSTART\n' "$(date -Is)" "$name" >> "$card/jobs.tsv"
    if "$python" -u "$@" >> "$card/$name.log" 2>&1; then
        code=0
    else
        code=$?
    fi
    printf '%s\t%s\t%d\n' "$(date -Is)" "$name" "$code" >> "$card/jobs.tsv"
    return "$code"
}

case "$profile" in
    fixed-reference-late-after-subset)
        test -s "$card/residual/trajectory_subset_complete.json"
        run_job fixed_reference_late -m "$module.run_fixed_reference" --mode late --output "$card/fixed_reference_late" \
            --archive-authorization "$authorization" "${common[@]}"
        ;;
    fixed-reference-late-only)
        run_job fixed_reference_late -m "$module.run_fixed_reference" --mode late --output "$card/fixed_reference_late" \
            --archive-authorization "$authorization" "${common[@]}"
        ;;
    fixed-reference)
        run_job fixed_reference_late -m "$module.run_fixed_reference" --mode late --output "$card/fixed_reference_late" \
            --archive-authorization "$authorization" "${common[@]}" || true
        reuse=(--late "$card/fixed_reference_late" --archive-authorization "$authorization" "${common[@]}")
        if [[ ${V5_ARCHIVE_CONTROL_REUSE:-0} == 1 && -s "$card/fixed_reference_late/complete.json" ]] &&
            run_job fixed_reference_reuse_preflight -m "$module.run_fixed_reference_reuse" --prove-only \
                --output "$card/fixed_reference_reuse_preflight" "${reuse[@]}"; then
            run_job fixed_reference_full -m "$module.run_fixed_reference_reuse" \
                --output "$card/fixed_reference_full" "${reuse[@]}"
        else
            run_job fixed_reference_full -m "$module.run_fixed_reference" --mode full --output "$card/fixed_reference_full" \
                "${common[@]}"
        fi
        ;;
    ensemble-k3-only)
        test -s "$card/hybrid/complete.json"
        run_job hybrid_k3_control -m "$module.run_ensemble_fusion" --phase hybrid --methods hybrid_k3 \
            --committee-cache "$card/nested_committee_cache" --output "$card/committee_and_representation" "${common[@]}"
        ;;
    ensemble)
        diagnostics="$card/committee_and_representation"
        run_job hybrid_k3_control -m "$module.run_ensemble_fusion" --phase hybrid --methods hybrid_k3 \
            --committee-cache "$card/nested_committee_cache" --output "$diagnostics" "${common[@]}" || true
        for phase in ensemble_early ensemble_middle; do
            run_job "$phase" -m "$module.run_ensemble_fusion" --phase "$phase" \
                --committee-cache "$card/nested_committee_cache" --output "$diagnostics" "${common[@]}" || true
        done
        ;;
    fusion-and-utility)
        diagnostics="$card/committee_and_representation"
        for phase in fusion_core fusion_fl; do
            run_job "$phase" -m "$module.run_ensemble_fusion" --phase "$phase" \
                --output "$diagnostics" "${common[@]}" || true
        done
        run_job batch_utility -m "$module.run_task_e" --output "$card/batch_utility" \
            --archive-authorization "$authorization" --committee-cache "$card/nested_committee_cache" \
            "${common[@]}"
        ;;
    utility-reporting)
        run_job utility_analysis -m "$module.analyze_task_e" --shard "$card/batch_utility" \
            --output "$card/utility_analysis"
        run_job utility_repeats -m "$module.repeat_utility_fits" --shard "$card/batch_utility" \
            --output "$card/utility_repeats" "${device[@]}"
        ;;
    *)
        printf 'Unknown continuation profile %s\n' "$profile" >&2
        exit 2
        ;;
esac
