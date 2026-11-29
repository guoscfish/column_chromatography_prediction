#!/usr/bin/env bash
set -euo pipefail
root=/1/column_chromatography_prediction
run="$root/benchmarks/random_hybrid_20261124"
python="$root/environment/venv/bin/python"
mode=$1
mkdir -p "$run"
cd "$root/worktree"
export GRADIO_ANALYTICS_ENABLED=False MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
deadline=$(date -d '2026-11-24 13:24:30 +0800' +%s)

phase() {
    local name=$1 method=$2 epochs=$3 cap=$4 seed gpu job status pid sampler parity=
    shift 4
    local path="$run/$name" available result=0
    local -a pids=() dirs=() extra_args=()
    available=$((deadline - $(date +%s)))
    if ((available < 45)); then
        printf 'skipped %s, %s seconds to reserved cutoff\n' "$name" "$available"
        return 0
    fi
    if ((cap > available)); then cap=$available; fi
    mkdir "$path"
    printf '%s\n' "$method $epochs $*" > "$path/config.txt"
    date -Is > "$path/started"
    date +%s%N > "$path/started_ns"
    (
        while true; do
            nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits >> "$path/gpu.csv"
            printf '%s,%s,%s\n' "$(date +%s%N)" "$(cat /sys/fs/cgroup/memory.current)" "$(awk '$1 == "usage_usec" {print $2}' /sys/fs/cgroup/cpu.stat)" >> "$path/cgroup.csv"
            sleep 1
        done
    ) &
    sampler=$!
    if [[ $name == smoke* ]]; then extra_args=(--check-parity); fi
    if [[ $name == full* ]]; then extra_args=(--progress); fi
    while (( $# )); do
        seed=$1; gpu=$2; shift 2
        job="$path/seed_$seed"; mkdir "$job"
        printf '%s\n' "$gpu" > "$job/gpu"
        CUDA_VISIBLE_DEVICES="$gpu" timeout --kill-after=10s "${cap}s" "$python" -u -m scripts.benchmark_qgeognn_cuda \
            --method "$method" --seed "$seed" --epochs "$epochs" "${extra_args[@]}" --output "$job/output" \
            > "$job/console.log" 2>&1 &
        pids+=("$!"); dirs+=("$job")
    done
    for i in "${!pids[@]}"; do
        status=0
        wait "${pids[$i]}" || status=$?
        printf '%s\n' "$status" > "${dirs[$i]}/exit"
        (( status == 0 )) || result=$status
    done
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
    date +%s%N > "$path/finished_ns"
    date -Is > "$path/finished"
    printf '%s %s %s\n' "$name" "$result" "$(cat "$path/finished")"
    if ((result)); then
        for job in "${dirs[@]}"; do tail -12 "$job/console.log"; done
    fi
    return "$result"
}

case "$mode" in
    smoke) phase smoke_random random 3 120 157 0 ;;
    smoke_retry) phase smoke_retry random 3 120 157 0 ;;
    short)
        phase A hybrid 15 150 157 0
        phase B hybrid 15 150 157 0 887 1
        phase C hybrid 15 150 157 0 887 1 2357 0 6101 1
        ;;
    full) phase full_random random 1000 360 157 0 ;;
    full_hybrid) phase full_hybrid hybrid 1000 360 2357 1 ;;
    *) exit 2 ;;
esac
