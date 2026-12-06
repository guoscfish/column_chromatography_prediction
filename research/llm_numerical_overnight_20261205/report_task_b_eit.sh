#!/usr/bin/env bash
set -euo pipefail

base=${1:?GPFS project root}
target=${2:?last budget to report or latest}
study="$base/llm_numerical_overnight_20261205"
deploy="$study/task_b_deploy_20261206"
v4="$base/numerical_al_v4_method_improvement_20261202/source"
v3="$base/numerical_al_v3_long_horizon_20261129/releases/bab9c9b2c6429ca3ea7e4ede0707234b4d9eb5fc2786982079885c6d6510b725"
reports="$study/task_b_analyses"
mkdir -p "$reports"
if [[ "$target" == latest ]]; then
    label="latest_$(date +%Y%m%dT%H%M%S)"
    scope=()
elif [[ "$target" =~ ^[0-9]+$ ]]; then
    label="L$target"
    scope=(--through-budget "$target")
else
    printf 'Unknown report target: %s\n' "$target" >&2
    exit 1
fi

exec 8>"$reports/.$label.lock"
flock -n 8
if [[ -d "$reports/$label" ]]; then
    printf 'Existing Task B analysis %s\n' "$reports/$label"
    exit 0
fi
snapshot=$(mktemp -d "$reports/.$label.XXXXXX")
cp "$study/task_b/status.json" "$snapshot/status_snapshot.json"
export PYTHONPATH="$deploy:$v4:$v3:$base/worktree"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$reports/.matplotlib"
cd "$base/worktree"
"$base/environment/venv/bin/python" -m research.llm_numerical_overnight_20261205.summarize_task_b \
    --run "$study/task_b" --inputs "$deploy/llm-numerical-task-b-inputs-20261206" \
    --output "$snapshot" "${scope[@]}"
mv -T "$snapshot" "$reports/$label"
printf 'Sealed Task B analysis %s\n' "$reports/$label"
