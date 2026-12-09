# Numerical Active Learning V5

本目录扩展 4g row-level 数值主动学习的正式验证。完整协议和比较窗口见 [研究方案](RESEARCH_PLAN.md) 与 [冻结配置](FROZEN_CONFIG.json)。按 [实现审计](IMPLEMENTATION_AUDIT.md) 和 [历史证据登记](HISTORICAL_EVIDENCE_REGISTER.md) 追溯既有实验。

| 任务 | 入口 | 结果与分析 |
| --- | --- | --- |
| A 残差感知梯度 IVR | `run_residual.py`、`crossfit.py`、`audit_residual.py` | [报告](RESIDUAL_IVR_REPORT.md) |
| B 委员会规模 | `run_ensemble_fusion.py`、`ensemble.py` | [报告](ENSEMBLE_SCALE_REPORT.md) |
| C Fixed-U0 | `run_fixed_reference.py`、`analyze_fixed_reference.py` | [报告](FIXED_REFERENCE_LONG_HORIZON_REPORT.md) |
| D 化学与 latent 融合 | `run_ensemble_fusion.py`、`representation_fusion.py` | [报告](REPRESENTATION_FUSION_REPORT.md) |
| E 真实收益与代理 | `run_task_e.py`、`recompute_historical_utility.py`、`replay_learning_proxy.py` | [报告](ACQUISITION_UTILITY_AND_HEADROOM_REPORT.md) |

训练回执、权重、GPU 日志及逐轮数据存于 GPFS 项目下的 `numerical_al_v5_comprehensive_20261209/`。42111 先跑 Hybrid K5/K10，接同卡 K3 与 Ensemble-IVR；42058 先跑残差交叉拟合和正式四臂，接 Fixed-U0、融合与反事实菜单。两端提供不同的物理 GPU 并使用同一 GPFS。restart 以相同源码、参数、GPU 资格和输出路径继续，读回已封存的进度。每轮增量标签只在有序 B32 写回执后使用。

[阶段结果](RESULTS.md) · [机制分析](MECHANISM_ANALYSIS.md) · [计算台账](COMPUTE_LEDGER.json) · [边界与限制](LIMITATIONS.md) · [后续研究决策](NEXT_STAGE_DECISION.md)
