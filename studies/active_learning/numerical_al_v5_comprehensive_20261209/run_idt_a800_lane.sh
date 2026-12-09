#!/usr/bin/env bash
set -Eeuo pipefail

# Use an isolated result root on IDT. Archived inputs remain read-only.
base=${1:?IDT project root}
run=${2:?IDT experiment root}
python=${3:?qualified Python path}
lane=${4:?lane identity}
slot=${5:?local GPU index}
uuid=${6:?physical GPU UUID}
module=studies.active_learning.numerical_al_v5_comprehensive_20261209
archive="$base/numerical_al_v3_long_horizon_20261129/trajectories_a100"
night="$base/llm_numerical_overnight_20261205"
formal="$base/formal_cuda/row4g_b32_20261124"
stage="$base/numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card"
lease="$formal/physical_gpu_leases/$uuid"
lane_root="$run/$lane"
parity="$lane_root/hardware"

case "$lane" in
    fixed_first) seeds=(--seed 157 --seed 887 --seed 2357) ;;
    fixed_second) seeds=(--seed 6101 --seed 12203) ;;
    fusion) seeds=() ;;
    *) exit 2 ;;
esac
[[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$slot")" == "$uuid" ]]
[[ -f "$lease/physical-gpu-$slot.lock" && -x "$python" ]]
cd "$base/worktree"
exec 8>"$lane_root/worker.lock"
flock -n 8

run_job() {
    local name=$1 code
    shift
    printf '%s\t%s\tSTART\n' "$(date -Is)" "$name" >> "$lane_root/jobs.tsv"
    if "$python" -u "$@" >> "$lane_root/$name.log" 2>&1; then code=0; else code=$?; fi
    printf '%s\t%s\t%d\n' "$(date -Is)" "$name" "$code" >> "$lane_root/jobs.tsv"
    return "$code"
}

if [[ ! -s "$parity/hardware_parity.json" ]]; then
    run_job hardware_parity -m research.scientific_active_learning_agent_20261207.track_b_purellm.hardware \
        --source "$night/task_d" --lease-root "$lease" --output "$parity" --gpu "$slot"
fi
"$python" - "$parity/hardware_parity.json" "$uuid" <<'VERIFY_CARD'
import json
from pathlib import Path
import sys

proof = json.loads(Path(sys.argv[1]).read_text())
if (proof["status"] != "PASS" or proof["gpu_uuid"] != sys.argv[2]
        or proof["passed_seeds"] != [157, 887, 2357, 6101, 12203]):
    raise SystemExit("IDT card did not pass the frozen five-seed experiment")
VERIFY_CARD
test ! -e "$run/abort.json"
while [[ ! -s "$run/armed.json" ]]; do
    test ! -e "$run/abort.json"
    sleep 15
done

common=(--v3 "$archive" --stage-a "$stage" --anchor-root "$formal/trajectories"
    --gpu "$slot" --lease-file "$lease/physical-gpu-$slot.lock"
    --hardware-parity "$parity/hardware_parity.json" --parity-source "$night/task_d")
case "$lane" in
    fixed_first|fixed_second)
        run_job fixed_reference_full -m "$module.run_fixed_reference" --mode full \
            --output "$lane_root/fixed_reference_full" "${seeds[@]}" "${common[@]}"
        ;;
    fusion)
        failed=0
        for phase in fusion_core fusion_fl; do
            run_job "$phase" -m "$module.run_ensemble_fusion" --phase "$phase" \
                --output "$lane_root/representation" "${common[@]}" || failed=1
        done
        (( failed == 0 ))
        ;;
esac
printf '{"lane":"%s","gpu_uuid":"%s","completed_at":"%s"}\n' "$lane" "$uuid" "$(date -Is)" > "$lane_root/complete.json"
