#!/usr/bin/env bash
# Run from the repository root on a host with an authorized GPFS SSH connection.
set -euo pipefail
: "${REMOTE_HOST:?set REMOTE_HOST to the allocated SSH host or alias, include SSH options as script arguments}"
R=/1/column_chromatography_prediction/scientific_ivr_complementarity_20261212
M=research/scientific_ivr_complementarity_20261212/mechanism
COPYFILE_DISABLE=1 tar --no-xattrs -cf - "$M/extract.py" \
 research/llm_numerical_revision_stagewise_20261206/mechanism.py \
 research/llm_numerical_overnight_20261205/stagewise_anchor_evidence.json \
 studies/active_learning/qgeognn_v2_row_sequential_b32/splits/row_seed_{157,887,2357,6101,12203}.csv |
 ssh "$@" "$REMOTE_HOST" "mkdir -p $R/mechanism && tar -xf - -C $R/mechanism"
ssh "$@" "$REMOTE_HOST" "set -e; source $R/env.sh; export CUDA_VISIBLE_DEVICES='' PYTHONPATH=$R/mechanism:\$PYTHONPATH
\$PY $R/mechanism/$M/extract.py --task-d \$SOURCE --out $R/mechanism/aggregates" | tee "$M/extract.log"
ssh "$@" "$REMOTE_HOST" "cd $R/mechanism && tar -cf - aggregates/*.csv" | tar -xf - -C "$M"
ssh "$@" "$REMOTE_HOST" "python3 - /1/column_chromatography_prediction" <"$M/scientific_repeats.py" >"$M/aggregates/scientific_repeats.csv"
