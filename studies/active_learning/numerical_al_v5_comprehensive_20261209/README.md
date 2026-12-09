# Numerical Active Learning V5

本目录扩展 4g row-level 数值主动学习的正式验证。完整协议和比较窗口见 [研究方案](RESEARCH_PLAN.md) 与 [冻结配置](FROZEN_CONFIG.json)。按 [实现审计](IMPLEMENTATION_AUDIT.md) 和 [历史证据登记](HISTORICAL_EVIDENCE_REGISTER.md) 追溯既有实验。

| 任务 | 入口 | 结果与分析 |
| --- | --- | --- |
| A 残差感知梯度 IVR | `run_residual.py`、`crossfit.py`、`audit_residual.py` | [报告](RESIDUAL_IVR_REPORT.md) |
| B 委员会规模 | `run_ensemble_fusion.py`、`ensemble.py` | [报告](ENSEMBLE_SCALE_REPORT.md) |
| C Fixed-U0 | `run_fixed_reference.py`、`analyze_fixed_reference.py` | [报告](FIXED_REFERENCE_LONG_HORIZON_REPORT.md) |
| D 化学与 latent 融合 | `run_ensemble_fusion.py`、`representation_fusion.py` | [报告](REPRESENTATION_FUSION_REPORT.md) |
| E 真实收益与代理 | `run_task_e.py`、`recompute_historical_utility.py`、`replay_learning_proxy.py` | [报告](ACQUISITION_UTILITY_AND_HEADROOM_REPORT.md) |

训练回执、权重、GPU 日志及逐轮数据存于 GPFS 项目下的 `numerical_al_v5_comprehensive_20261209/`。42111 跑 Hybrid K5/K10、同卡 K3 与 Ensemble-IVR。42058 跑残差交叉拟合、R0–R3 正式四臂和 Fixed-U0。两张物理卡共享同一 GPFS。融合与反事实重训由先完成本卡队列的一端原子领取，实际执行设备写入回执。恢复执行时沿用源码、参数、GPU 资格和输出路径，读回已封存的进度。每轮增量标签只在有序 B32 写回执后使用。[接续规则](dispatch_shared_tail.sh) · [两卡切换回执](results/live_start/shared_tail/armed.json)

GPFS 的 `metrics/final/` 收集有终止回执的正式轨迹，生成原始逐轮开发指标、配对 AULC、右截尾预算、严格单因素差分和覆盖。共同状态反事实由 E 自己的完成回执触发分析，额外重复只改变训练初始化与训练随机种子。[轨迹汇总](summarize_runs.py) · [覆盖汇总](summarize_geometry.py) · [终止后收集](finalize_when_sealed.sh)

42058 上每个 seed 在本轮 R0 的 L333 全梯度文件和 L365 重训均精确复现后，可按同一物理设备缓存键复用已封存 V3 row bank。缓存只在 checkpoint 文件与有序 L/U 完全一致时命中，也供同卡 Fixed-U0 使用。[缓存资格与写入器](reuse_gradient_banks.py) · [初期资格回执](results/live_start/metrics/gradient_bank_reuse/)

Fixed-U0 的晚期匹配分叉完成后，队列会核验五个 seed 上同卡重训、验证输出及整条历史 Current-U 有序采集链。全部匹配时，完整长程实验复用已封存的 Current-U 对照。资格未通过时，队列按原合同重跑两臂。[复用检查](verify_fixed_reference_control.py) · [切换回执](results/live_start/shared_tail/fixed_reference_dispatch.json)

两个实际 L525 状态的 CPU 梯度对照显示，seed 887 的 R1–R3 有序 B32 和 Fixed-U0 批次受到设备浮点差异影响。逐行 GPU 缓冲原型的启用条件是空闲物理 GPU 上的整池矩阵、风险分数和有序 B32 通过同卡复算。[原型与资格结果](BUFFERED_ROW_GRADIENT_QUALIFICATION.md)

[阶段结果](RESULTS.md) · [机制分析](MECHANISM_ANALYSIS.md) · [计算台账](COMPUTE_LEDGER.json) · [边界与限制](LIMITATIONS.md) · [后续研究决策](NEXT_STAGE_DECISION.md)
