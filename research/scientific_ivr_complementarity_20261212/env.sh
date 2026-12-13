#!/usr/bin/env bash
export GPFS=/1/column_chromatography_prediction
export R=$GPFS/scientific_ivr_complementarity_20261212
export SHORT=$GPFS/lmabo_adaptive_acquisition_20261209/phase0b_20261211
export NIGHT=$GPFS/llm_numerical_overnight_20261205
export SOURCE=$NIGHT/task_d
export STAGE=$GPFS/numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card
export FORMAL=$GPFS/formal_cuda/row4g_b32_20261124
export A=$GPFS/llm_numerical_revision_stagewise_20261206
export PY=$GPFS/environment/venv/bin/python
export V3=$GPFS/numerical_al_v3_long_horizon_20261129/releases/bab9c9b2c6429ca3ea7e4ede0707234b4d9eb5fc2786982079885c6d6510b725
export V4=$GPFS/numerical_al_v4_method_improvement_20261202/source
export SCI=$GPFS/scientific_active_learning_agent_20261207
export PYTHONPATH="$R/release:$SHORT/release_v3:$A/deploy:$A/deploy_recovery_2357:$NIGHT/source_task_d_20261206:$V4:$V3:$NIGHT/source_task_c:$GPFS/worktree:$SCI/migration_42030.etslFn:$SCI/release.cnY72o:$SCI/release.HD6mIP"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=$R/mpl
cd "$GPFS/worktree" || exit 1
