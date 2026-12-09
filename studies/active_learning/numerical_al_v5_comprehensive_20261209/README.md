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

GPFS 的 `metrics/final/` 收集有终止回执的正式轨迹，生成原始逐轮开发指标、配对 AULC、右截尾预算、严格单因素差分和覆盖。共同状态反事实由 E 自己的完成回执触发分析，额外重复只改变训练初始化与训练随机种子。[轨迹汇总](summarize_runs.py) · [覆盖汇总](summarize_geometry.py) · [终止后收集](finalize_when_sealed.sh)

42058 上每个 seed 在本轮 R0 的 L333 全梯度文件和 L365 重训均精确复现后，可按同一物理设备缓存键复用已封存 V3 row bank。缓存只在 checkpoint 文件与有序 L/U 完全一致时命中，也供同卡 Fixed-U0 使用。[缓存资格与写入器](reuse_gradient_banks.py) · [初期资格回执](results/live_start/metrics/gradient_bank_reuse/)

[阶段结果](RESULTS.md) · [机制分析](MECHANISM_ANALYSIS.md) · [计算台账](COMPUTE_LEDGER.json) · [边界与限制](LIMITATIONS.md) · [后续研究决策](NEXT_STAGE_DECISION.md)
