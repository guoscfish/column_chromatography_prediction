#!/usr/bin/env bash
set -euo pipefail
umask 077

runtime=${1:?private stagewise runtime directory}
original=${2:?private historical Task D runtime directory}
port=${3:?verified EIT SSH port}
deadline=${4:?verified soft deadline in Unix seconds or its trusted file}
python=${5:?Mac Python with qualified OpenAI SDK}
recover_job=${6:-}
recovery_mode=${7:-recover}
gpfs=/1/column_chromatography_prediction/llm_numerical_revision_stagewise_20261206
module=research.llm_numerical_revision_stagewise_20261206.gateway
cd "$(dirname "$0")/../.."

if [[ ${STAGEWISE_WAIT_FOR_PRIOR_DISPATCH:-0} == 1 ]]; then
    printf 'Waiting for the current dispatcher to finish its last physical request.\n'
    "$python" - "$runtime/journal/round.lock" <<'PY'
import fcntl
from pathlib import Path
import sys

with Path(sys.argv[1]).open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
PY
fi

deadline_args=(--deadline "$deadline")
if [[ "$deadline" == /* ]]; then deadline_args=(--deadline-file "$deadline"); fi
relay_args=(--runtime "$runtime" "${deadline_args[@]}" --remote-root "$gpfs" --ssh-port "$port")
if [[ -n "${STAGEWISE_REMOTE_DEPLOY:-}" ]]; then
    relay_args+=(--remote-deploy "$STAGEWISE_REMOTE_DEPLOY")
fi
"$python" -u -m "$module" relay "${relay_args[@]}" >>"$runtime/relay.log" 2>&1 &
relay_pid=$!
trap 'kill "$relay_pid" 2>/dev/null || true' EXIT
printf 'Mac relay PID %s\n' "$relay_pid"
dispatch_args=(--runtime "$runtime" --journal "$runtime/journal" "${deadline_args[@]}")
dispatch_args+=(--authorization "$runtime/authorization_outbound.json")
dispatch_args+=(--qualification "$original/qualification_release.json")
dispatch_args+=(--model-lock "$original/gateway_journal/provider_model_lock.json")
if [[ -n "$recover_job" ]]; then
    case "$recovery_mode" in
        recover) dispatch_args+=(--recover-job "$recover_job") ;;
        qualify) dispatch_args+=(--qualify-job "$recover_job") ;;
        *) printf 'Expected recover or qualify.\n' >&2; exit 2 ;;
    esac
fi
"$python" -u -m "$module" dispatch "${dispatch_args[@]}"
