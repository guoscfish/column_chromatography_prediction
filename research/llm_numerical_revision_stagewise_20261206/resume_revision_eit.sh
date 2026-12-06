#!/usr/bin/env bash
set -euo pipefail

gpfs=${1:?GPFS project root}
deployment=${2:?new study source deployment}
task_d_deployment=${3:?qualified Task D source and data deployment}
deadline_file=${4:?verified safe cutoff file}
output="$gpfs/llm_numerical_revision_stagewise_20261206/b"
watcher="$deployment/research/llm_numerical_revision_stagewise_20261206/watch_revision_eit.sh"

exec 8>"$output/.successor.lock"
flock -n 8

while true; do
    IFS= read -r deadline <"$deadline_file"
    if [[ ! $deadline =~ ^[0-9]{10}$ ]] || (( $(date +%s) + 150 >= deadline )); then
        printf 'B successor has no verified compute window.\n' >&2
        exit 1
    fi
    if flock -n "$output/.watch.lock" true; then
        exec bash "$watcher" "$gpfs" "$deployment" "$task_d_deployment" "$deadline"
    fi
    sleep 15
done
