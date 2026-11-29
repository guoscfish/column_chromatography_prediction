# 封存研究的复现命令

从仓库根目录运行下列 Conda `fish` 命令。原报告及其校验清单保存发表时的内容和环境信息。各组的输入位置、用途和运行限制见相应原报告。

需要复算时，先运行对应的只读 `--check`，再在复算副本中执行会写入派生文件的命令。完整复算需要原研究声明的本地缓存和其他输入。

## 历史主动学习综合诊断

封存校验与主分析见[原说明](comprehensive_history_diagnostics_20261112/README.md)。

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 conda run --no-capture-output -n fish python -B studies/active_learning/comprehensive_history_diagnostics_20261112/scripts/finalize.py --check

# 仅在输入锁一致、需要复算时执行；不启动实验。
conda run --no-capture-output -n fish python -B studies/active_learning/comprehensive_history_diagnostics_20261112/scripts/analyze_learning.py
conda run --no-capture-output -n fish python -B studies/active_learning/comprehensive_history_diagnostics_20261112/scripts/analyze_additional_methods.py
conda run --no-capture-output -n fish python -B studies/active_learning/comprehensive_history_diagnostics_20261112/scripts/analyze_behavior.py
conda run --no-capture-output -n fish python -B studies/active_learning/comprehensive_history_diagnostics_20261112/scripts/analyze_reasoning.py
conda run --no-capture-output -n fish python -B studies/active_learning/comprehensive_history_diagnostics_20261112/scripts/analyze_model_signals.py
conda run --no-capture-output -n fish python -B studies/active_learning/comprehensive_history_diagnostics_20261112/scripts/analyze_gain_links.py
conda run --no-capture-output -n fish python -B studies/active_learning/comprehensive_history_diagnostics_20261112/scripts/write_quantitative_reports.py
```

单独复算选样行为见[原说明](comprehensive_history_diagnostics_20261112/ACQUISITION_BEHAVIOR.md)。

```sh
PYTHONDONTWRITEBYTECODE=1 conda run --no-capture-output -n fish python \
  studies/active_learning/comprehensive_history_diagnostics_20261112/scripts/analyze_behavior.py
```

科学推理分析、抽核与图表见[原说明](comprehensive_history_diagnostics_20261112/SCIENTIFIC_REASONING_AUDIT.md)。

```sh
conda run --no-capture-output -n fish python -B studies/active_learning/comprehensive_history_diagnostics_20261112/scripts/analyze_reasoning.py
conda run --no-capture-output -n fish python -B studies/active_learning/comprehensive_history_diagnostics_20261112/scripts/review_reasoning_cases.py
MPLCONFIGDIR=/tmp/codex_reasoning_mpl conda run --no-capture-output -n fish python -B studies/active_learning/comprehensive_history_diagnostics_20261112/scripts/plot_reasoning.py
```

## LLM 决策行为偏好

偏好拟合与测试见[原说明](llm_decision_behavior_audit_20261116/PREFERENCE_RESULTS.md)。

```sh
conda run --no-capture-output -n fish python -B studies/active_learning/llm_decision_behavior_audit_20261116/preferences.py --states studies/active_learning/llm_decision_behavior_audit_20261116/states.json.xz --bootstrap 100 --negative-seeds 7001 7002 7003
conda run --no-capture-output -n fish python -B -m unittest discover -s studies/active_learning/llm_decision_behavior_audit_20261116/tests -p 'test_preferences.py' -v
```

## 历史决策机制后续诊断

只读封存校验与离线复算见[原说明](decision_mechanism_followup_20261117/README.md)。

```sh
PYTHONDONTWRITEBYTECODE=1 conda run --no-capture-output -n fish python -B studies/active_learning/decision_mechanism_followup_20261117/run.py --check
```

```sh
PYTHONDONTWRITEBYTECODE=1 conda run --no-capture-output -n fish python -B studies/active_learning/decision_mechanism_followup_20261117/run.py --recompute --config studies/active_learning/decision_mechanism_followup_20261117/config.json
```

LLM 来源分析、前缀核对与测试见[原说明](decision_mechanism_followup_20261117/LLM_REPRODUCIBILITY.md)。

```sh
conda run --no-capture-output -n fish python -B studies/active_learning/decision_mechanism_followup_20261117/llm_reproducibility.py
conda run --no-capture-output -n fish python -B studies/active_learning/decision_mechanism_followup_20261117/llm_prefix_diagnostic.py
conda run --no-capture-output -n fish python -B -m unittest discover -s studies/active_learning/decision_mechanism_followup_20261117/tests -p 'test_llm*.py' -v
```

## 体积响应与纠错审计

预测评估、报告与封存校验见[原说明](volume_response_retry_audit_20261117/README.md)。

```sh
conda run --no-capture-output -n fish python -B studies/active_learning/volume_response_retry_audit_20261117/evaluate_controls.py
conda run --no-capture-output -n fish python -B studies/active_learning/volume_response_retry_audit_20261117/report_controls.py
conda run --no-capture-output -n fish python -B studies/active_learning/volume_response_retry_audit_20261117/write_overview.py
conda run --no-capture-output -n fish python -B studies/active_learning/volume_response_retry_audit_20261117/verify.py --check
```

审计图表见[原说明](volume_response_retry_audit_20261117/AUDIT_FIGURES.md)。

```sh
PYTHONDONTWRITEBYTECODE=1 conda run --no-capture-output -n fish python -B studies/active_learning/volume_response_retry_audit_20261117/make_audit_figures.py
```

纠错上下文审计与测试见[原说明](volume_response_retry_audit_20261117/RETRY_CONTEXT_AUDIT.md)。

```sh
conda run --no-capture-output -n fish python -B studies/active_learning/volume_response_retry_audit_20261117/retry_context_audit.py
conda run --no-capture-output -n fish python -B studies/active_learning/volume_response_retry_audit_20261117/finalize_retry_audit.py
conda run --no-capture-output -n fish python -B -m unittest discover -s studies/active_learning/volume_response_retry_audit_20261117/tests -p 'test_retry_context_audit.py' -v
```
