# CW-visible Free LLM32 five-seed rerun

The isolated Sol/xhigh rerun completed L333–L1485 for all five seeds (157, 887, 2357, 6101 and 12203), with 36 accepted and trained batches of 32 per seed. The [final publication](../../../reports/free_cw_final_20261112/README.md) includes the learning curves, paired comparisons, scientific records and lossless transport receipts. The scientific protocol, full input, validation barriers, initialization and scratch fitting remain frozen.

`immediate_retry_20261102/controller_overlay.py` is a historical controller. Its retry and scheduling amendments describe the configuration at that point in the run. The final publication records the completed results and execution history.

`PROTOCOL.md`, `SCHEMA_DIFF.md` and early launch reports are immutable historical documents. Their original finite retry and serial scheduling descriptions were superseded by `parallel_execution_amendment.json`, `persistent_20261102_v2/authorization.json`, `transport_recovery_20261102/*authorization.json`, `http403_recovery_20261102/authorization.json`, and finally `immediate_retry_20261102/authorization.json`. Read these in that order. Do not edit a frozen file or its binding to resume a run.

The historical [five-method CW-gradient comparison](../../../reports/five_methods_cw_gradient_20261103/README.md) uses two shared seeds for NoCW, original Free32, Free16 + CW-LCMD16, CW-gradient LCMD32 and numerical Hybrid32.

The repository keeps compact decisions, receipt metadata, source snapshots, policies and validation outputs. Full requests/catalogs, raw SSE mirrors, model/runtime payloads, logs and live process state remain local under the repository's existing runtime policy. A fresh clone therefore does not include the original local data, initial checkpoints or credentials required to execute the study. API key values are never committed.

Obsolete preparation copies in `setup_attempts/` and mock `dry_run/` payloads were removed before publication. `publication_20261102/cleanup_manifest.json` preserves their file names, sizes and hashes. The authoritative frozen source, original offline checks and all real experimental lineage remain intact. Publication never reads test truth or feeds reports back into selection.

To audit the existing local run without sending a request:

```sh
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python studies/active_learning/free_cw_sol61_xhigh_five_to1485_20261101/immediate_retry_20261102/controller_overlay.py validate
```

To re-export the final results from the local run:

```sh
python scripts/studies/export_free_cw_final_20261112.py --output reports/<new-output-directory>
```
