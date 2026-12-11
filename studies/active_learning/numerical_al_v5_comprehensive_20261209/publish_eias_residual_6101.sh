#!/usr/bin/env bash
set -euo pipefail

base=${1:?EIAS project root}
python=${2:?qualified Python executable}
root="$base/numerical_al_v5_comprehensive_20261209"
module=studies.active_learning.numerical_al_v5_comprehensive_20261209.merge_residual_shards
uuid=GPU-3622e954-8ac2-855a-a506-7ea0f1729122
source="$root/dispatch_20261210/residual_6101"
incoming="$root/metrics/rebalance_incoming"
target="$incoming/residual_6101"
parity="$root/hardware/$uuid/hardware_parity.json"
parity_source="$base/llm_numerical_overnight_20261205/task_d"

export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$base/worktree/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$incoming"
exec 8>"$incoming/.publish-residual_6101.lock"
flock -n 8
cd "$base/worktree"

while [[ ! -s "$source/trajectory_complete.json" ]]; do sleep 60; done

verify_publish() {
    local report=$1
    (cd "$report"; sha256sum -c manifest.sha256 >/dev/null)
    "$python" - "$source" "$report" "$uuid" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

source, published = map(Path, sys.argv[1:3])
uuid = sys.argv[3]
report = json.loads((published / "report.json").read_text())
contract = source / "trajectory_contract.json"
terminal = source / "trajectory_complete.json"
if (report["mode"] != "fresh" or report["contract"]["seeds"] != [6101]
        or report["contract"]["qualified_device"]["gpu_uuid"] != uuid
        or report["contract_sha256"] != sha256(contract.read_bytes()).hexdigest()
        or report["completion_sha256"] != sha256(terminal.read_bytes()).hexdigest()
        or (published / "eias_complete.json").read_bytes() != terminal.read_bytes()):
    raise SystemExit("Residual export does not match the sealed EIAS seed 6101 run")
PY
}

if [[ ! -e "$target" ]]; then
    scratch=$(mktemp -d "$incoming/.residual_6101.XXXXXX")
    trap 'rm -rf -- "$scratch"' EXIT
    "$python" -m "$module" audit --mode fresh --root "$source" --parity "$parity" \
        --parity-source "$parity_source" --output "$scratch/report"
    cp "$source/trajectory_complete.json" "$scratch/report/eias_complete.json"
    (cd "$scratch/report"; find . -type f ! -name manifest.sha256 -print0 | sort -z | xargs -0 sha256sum) \
        > "$scratch/report/manifest.sha256"
    verify_publish "$scratch/report"
    mv -T "$scratch/report" "$target"
else
    verify_publish "$target"
fi

marker=$(mktemp "$incoming/.residual_6101.finished.XXXXXX")
printf 'Verified EIAS export %s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" > "$marker"
mv -T "$marker" "$incoming/residual_6101.finished"
