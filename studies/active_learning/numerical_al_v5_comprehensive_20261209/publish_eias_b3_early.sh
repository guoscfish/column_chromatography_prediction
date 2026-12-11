#!/usr/bin/env bash
set -euo pipefail

base=${1:?EIAS project root}
python=${2:?qualified Python executable}
root="$base/numerical_al_v5_comprehensive_20261209"
module=studies.active_learning.numerical_al_v5_comprehensive_20261209.publish_ensemble_b3
phase=ensemble_early
first="$root/dispatch_20261210/b3_early_first/$phase"
second="$root/dispatch_20261210/b3_early_second/$phase"
parity_first="$root/hardware/GPU-5f7ff664-939c-b7c4-c3a7-21ffd14ac07f/hardware_parity.json"
parity_second="$base/scientific_active_learning_agent_20261207/experiment/hardware/GPU-0e1e1de5-432b-d649-2272-2e526ce6b2b4/hardware_parity.json"
if [[ $# -ge 3 ]]; then parity_second=$3; fi
parity_source="$base/llm_numerical_overnight_20261205/task_d"
out="$root/metrics/final"

export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$base/worktree/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$out"
exec 8>"$out/.publish-$phase.lock"
flock -n 8
cd "$base/worktree"

while [[ ! -s "$first/complete.json" || ! -s "$second/complete.json" ]]; do sleep 60; done
if [[ ! -e "$out/$phase" ]]; then
    "$python" -m "$module" --phase "$phase" --shard "$first" --shard "$second" \
        --parity "$parity_first" --parity "$parity_second" --parity-source "$parity_source" \
        --geometry --output "$out/$phase"
fi
(cd "$out/$phase"; sha256sum -c manifest.sha256 >/dev/null)

"$python" - "$out/$phase/idt_complete.json" "$first" "$second" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

published, first, second = map(Path, sys.argv[1:])
report = json.loads(published.read_text())
origins = {first.resolve(): [157, 887, 2357], second.resolve(): [6101, 12203]}
if report["phase"] != "ensemble_early" or len(report["source_shards"]) != len(origins):
    raise SystemExit("Unexpected early Ensemble-IVR publication scope")
for shard in report["source_shards"]:
    source = Path(shard["phase_root"]).resolve()
    if (shard["seeds"] != origins.pop(source, None)
            or shard["contract_sha256"] != sha256((source / "contract.json").read_bytes()).hexdigest()
            or shard["complete_sha256"] != sha256((source / "complete.json").read_bytes()).hexdigest()):
        raise SystemExit(f"Early Ensemble-IVR export does not match its sealed EIAS shard: {source}")
PY

marker=$(mktemp "$out/.$phase.finished.XXXXXX")
printf 'Verified EIAS export %s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" > "$marker"
mv -T "$marker" "$out/$phase.finished"
