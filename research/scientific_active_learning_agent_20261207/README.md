# 4g Row 科学主动学习研究

四条研究线共享原 QGeoGNN、L333/B32、五个 seed 和数据权限。实验从 2026-12-07 的初始状态开始记录。

- [执行摘要](EXECUTIVE_SUMMARY.md) · [LLM 策略已封存学习曲线](figures/paid_short_window_learning_curves.png) · [N0 和 H2 的五种子完整曲线](figures/h2_l653_learning_curves.png)
- [实验合同与推进标准](EXPERIMENT_CONTRACT.md)
- [研究假设](RESEARCH_HYPOTHESES.md)
- [调度与恢复](PARALLEL_EXECUTION_PLAN.md)
- [资源与运行清单](RUN_MANIFEST.json) · [预算和消耗](COMPUTE_LEDGER.json) · [执行进度](PROGRESS.md)
- [数值机制](track_a_numerical/) · [Scientific PureLLM](track_b_purellm/) · [定量反馈](track_c_quantitative_feedback/) · [自适应 Agent](track_d_agent/)
- [相关工作和创新性对照](literature/LITERATURE_MATRIX.md) · [证据和研究判断](FINAL_DECISION.md)

```sh
python -m research.scientific_active_learning_agent_20261207.run --help
python -m research.scientific_active_learning_agent_20261207.run summary --run "$RUN" --output "$SUMMARY"
```
