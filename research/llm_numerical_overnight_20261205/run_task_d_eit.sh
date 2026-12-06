#!/usr/bin/env bash
set -euo pipefail

gpfs=${1:?GPFS project root}
deploy=${2:?isolated Task D source and data root}
deadline=${3:?latest start time as Unix seconds}
entry=${4:-task_d}
case "$entry" in
    task_d|resume_task_d) ;;
    *) exit 1 ;;
esac
rounds=(0 1 2)
subset=
subset_args=()
if (( $# > 4 )); then
    if [[ $# != 6 || "$entry" != resume_task_d || "$5" != --r2-subset || -z "$6" ]]; then
        printf 'R2 subset usage: resume_task_d --r2-subset SEED,SEED\n' >&2
        exit 2
    fi
    subset=$6
    rounds=(2)
    subset_args=(--r2-subset-seeds "$subset")
fi
night="$gpfs/llm_numerical_overnight_20261205"
output="$night/task_d"
target=GPU-a610f2f9-1387-88fd-7e51-e701958157aa
formal="$gpfs/formal_cuda/row4g_b32_20261124"
v3="$gpfs/numerical_al_v3_long_horizon_20261129/releases/bab9c9b2c6429ca3ea7e4ede0707234b4d9eb5fc2786982079885c6d6510b725"
v4="$gpfs/numerical_al_v4_method_improvement_20261202/source"
stage_a="$gpfs/numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card"
lease="$formal/physical_gpu_leases/$target"
python="$gpfs/environment/venv/bin/python"

test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 0)" = "$target"
test -f "$output/qualification_release.json"
test -f "$lease/physical-gpu-0.lock"
mkdir -p "$output/outbox"
exec 9>"$output/.coordinator.lock"
flock -n 9
export PYTHONPATH="$deploy:$v4:$v3:$night/source_task_c:$gpfs/worktree"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES="$target" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$gpfs/worktree"

ours() {
    "$python" -u -m "research.llm_numerical_overnight_20261205.$entry" \
        --output "$output" --data-root "$deploy" --anchor-root "$formal/trajectories" \
        --stage-a "$stage_a" --lease-root "$lease" --gpu 0 "${subset_args[@]}" "$@"
}

for round in "${rounds[@]}"; do
    if [[ -f "$output/round_${round}_complete" ]]; then
        continue
    fi
    until flock -n "$lease/physical-gpu-0.lock" true; do
        if (( $(date +%s) >= deadline )); then exit 0; fi
        sleep 20
    done
    if (( $(date +%s) >= deadline )); then exit 0; fi
    ours --mode stage --round "$round"
    while (( $(date +%s) < deadline )); do
        pending=0
        for request in "$output"/outbox/d-formal-*-r"$round"*/request.json; do
            if [[ -n "$subset" ]]; then
                job=${request%/*}; job=${job##*/}; job=${job#d-formal-*-}; seed=${job%%-*}
                if [[ ",$subset," != *",$seed,"* ]]; then continue; fi
            fi
            if [[ -f "$request" && ! -f "${request%/*}/provider_reply.json" ]]; then pending=1; fi
        done
        if (( pending )); then
            sleep 15
            continue
        fi
        ours --mode advance --round "$round"
        status=$("$python" - "$output/status.json" "$subset" <<'PY'
from pathlib import Path
import json
import sys

record = json.loads(Path(sys.argv[1]).read_bytes())
if sys.argv[2]:
    seeds = [int(value) for value in sys.argv[2].split(",")]
    if record["status"] != "PARTIAL" or record.get("subset_seeds") != seeds:
        raise SystemExit("R2 subset status does not match its own manifest")
    print(record["subset_status"])
else:
    print(record["status"])
PY
)
        case "$status" in
            COMPLETE|NODE_COMPLETE)
                if [[ -n "$subset" ]]; then exit 1; fi
                touch "$output/round_${round}_complete"
                break
                ;;
            SUBSET_COMPLETE)
                if [[ -z "$subset" ]]; then exit 1; fi
                printf 'Completed R2 for subset %s. Formal pilot remains PARTIAL.\n' "$subset"
                exit 0
                ;;
            PARTIAL)
                if "$python" - "$output/outbox" "$round" "$subset" <<'PY'
from pathlib import Path
import sys

outbox, round_number = Path(sys.argv[1]), sys.argv[2]
requests = list(outbox.glob(f"d-formal-*-r{round_number}*/request.json"))
if sys.argv[3]:
    seeds = set(sys.argv[3].split(","))
    requests = [path for path in requests if path.parent.name.split("-")[3] in seeds]
pending = any(not path.with_name("provider_reply.json").is_file() for path in requests)
unavailable = any(path.with_name("unavailable.json").is_file()
                  and not path.with_name("accepted_proposal.json").is_file() for path in requests)
sys.exit(0 if unavailable and not pending else 1)
PY
                then
                    printf 'Paused at round %s with unavailable proposals\n' "$round"
                    exit 0
                fi
                sleep 15
                ;;
            *) exit 1 ;;
        esac
    done
    if [[ ! -f "$output/round_${round}_complete" ]]; then
        printf 'Paused before the next task at the overnight deadline\n'
        exit 0
    fi
done
