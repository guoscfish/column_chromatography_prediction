#!/usr/bin/env bash
set -euo pipefail

base=${1:?IDT project root}
run=${2:?IDT experiment root}
python=${3:?qualified Python executable}
shift 3
phases=(ensemble_early ensemble_middle residual_6101 residual_12203)
if (( $# )); then phases=("$@"); fi
module=studies.active_learning.numerical_al_v5_comprehensive_20261209
queue="$run/rebalance"
publish="$run/publish"
parity_source="$base/llm_numerical_overnight_20261205/task_d"

export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$base/worktree/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$publish"
exec 8>"$publish/rebalance-collector.lock"
flock -n 8
cd "$base/worktree"

scratch=
trap 'if [[ -n "$scratch" ]]; then rm -rf -- "$scratch"; fi' EXIT

owner_parity() {
    local name=$1 contract=$2 owner lane slot time extra parity
    shift 2
    IFS=$'\t' read -r owner lane slot time extra < "$queue/$name/owner.tsv" || return
    if [[ ! "$owner" =~ ^GPU-[[:xdigit:]-]{36}$ || ! "$lane" =~ ^[[:alnum:]_][[:alnum:]_-]*$ ||
          ! "$slot" =~ ^[0-9]+$ || -z "$time" || -n "$extra" ]]; then
        printf 'Invalid dispatcher owner receipt for %s\n' "$name" >&2
        return 1
    fi
    parity="$run/$lane/hardware/hardware_parity.json"
    "$python" - "$contract" "$parity" "$owner" "$slot" "$queue/$name/complete.json" "$name" "$@" <<'PY' || return
from hashlib import sha256
import json
from pathlib import Path
import sys

contract, parity, uuid, slot, dispatcher_done, name, *seeds = sys.argv[1:]
record = json.loads(Path(contract).read_text())
hardware = record["qualified_device"]
if (record["seeds"] != [int(seed) for seed in seeds] or hardware["gpu_uuid"] != uuid
    or Path(hardware["lease_file"]).name != f"physical-gpu-{slot}.lock"
    or sha256(Path(parity).read_bytes()).hexdigest() != hardware["hardware_parity_sha256"]):
    raise SystemExit(f"Owner, qualified hardware, or seed assignment differs for {name}")
done = Path(dispatcher_done)
if done.is_file():
    receipt = json.loads(done.read_text())
    if (receipt["job"], receipt["gpu_uuid"]) != (name, uuid):
        raise SystemExit(f"Dispatcher completion differs from the owner for {name}")
PY
    printf '%s\n' "$parity"
}

verified_publish() {
    local target=$1
    [[ -s "$target/idt_complete.json" && -s "$target/manifest.sha256" ]]
    (cd "$target"; sha256sum -c manifest.sha256 >/dev/null)
}

collect_b3() {
    local phase=$1 target first second first_parity second_parity
    target="$publish/$phase"
    if [[ -e "$target" ]]; then
        verified_publish "$target"
        return
    fi
    if [[ "$phase" == ensemble_early ]]; then
        first="$queue/early_first/results/$phase"
        second="$queue/early_second/results/$phase"
        if [[ ! -s "$first/complete.json" || ! -s "$second/complete.json" ]]; then return 0; fi
        first_parity=$(owner_parity early_first "$first/contract.json" 157 887 2357)
        second_parity=$(owner_parity early_second "$second/contract.json" 6101 12203)
        "$python" -m "$module.publish_ensemble_b3" --phase "$phase" --shard "$first" --shard "$second" \
            --parity "$first_parity" --parity "$second_parity" --parity-source "$parity_source" \
            --geometry --output "$target" >> "$publish/$phase.log" 2>&1
    else
        first="$queue/middle/results/$phase"
        if [[ ! -s "$first/complete.json" ]]; then return 0; fi
        first_parity=$(owner_parity middle "$first/contract.json" 157 887 2357 6101 12203)
        "$python" -m "$module.publish_ensemble_b3" --phase "$phase" --shard "$first" \
            --parity "$first_parity" --parity-source "$parity_source" --geometry \
            --output "$target" >> "$publish/$phase.log" 2>&1
    fi
    verified_publish "$target"
    printf '%s Published sealed IDT %s\n' "$(date -Is)" "$phase"
}

collect_residual() {
    local name=$1 target source parity
    target="$publish/$name"
    source="$queue/$name/results"
    if [[ -e "$target" ]]; then
        verified_publish "$target"
        return
    fi
    if [[ ! -s "$source/trajectory_complete.json" ]]; then return 0; fi
    parity=$(owner_parity "$name" "$source/trajectory_contract.json" "${name#residual_}")
    scratch=$(mktemp -d "$publish/.$name.XXXXXX")
    "$python" -m "$module.merge_residual_shards" audit --mode fresh --root "$source" \
        --parity "$parity" --parity-source "$parity_source" --output "$scratch/report" >> "$publish/$name.log" 2>&1
    cp "$source/trajectory_complete.json" "$scratch/report/idt_complete.json"
    cp "$queue/$name/owner.tsv" "$scratch/report/idt_owner.tsv"
    "$python" - "$scratch/report" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

report = Path(sys.argv[1])
declared = json.loads((report / "report.json").read_text())["completion_sha256"]
if sha256((report / "idt_complete.json").read_bytes()).hexdigest() != declared:
    raise SystemExit("Residual terminal SHA changed between audit and publication")
PY
    (cd "$scratch/report"; find . -type f ! -name manifest.sha256 -print0 | sort -z | xargs -0 sha256sum) \
        > "$scratch/report/manifest.sha256"
    verified_publish "$scratch/report"
    mv -T "$scratch/report" "$target"
    rmdir -- "$scratch"
    scratch=
    printf '%s Published sealed IDT %s\n' "$(date -Is)" "$name"
}

while :; do
    pending=0
    for phase in "${phases[@]}"; do
        case "$phase" in
            ensemble_early|ensemble_middle) collect_b3 "$phase" ;;
            residual_6101|residual_12203) collect_residual "$phase" ;;
            *) exit 2 ;;
        esac
        if [[ ! -s "$publish/$phase/manifest.sha256" ]]; then pending=1; fi
    done
    if (( pending == 0 )); then break; fi
    sleep 60
done
