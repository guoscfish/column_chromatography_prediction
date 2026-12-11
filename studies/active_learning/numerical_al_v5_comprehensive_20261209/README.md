# Numerical Active Learning V5

本目录扩展 4g row-level 数值主动学习的正式验证。完整协议和比较窗口见 [研究方案](RESEARCH_PLAN.md) 与 [冻结配置](FROZEN_CONFIG.json)。按 [实现审计](IMPLEMENTATION_AUDIT.md) 和 [历史证据登记](HISTORICAL_EVIDENCE_REGISTER.md) 追溯既有实验。

| 任务 | 入口 | 结果与分析 |
| --- | --- | --- |
| A 残差感知梯度 IVR | `run_residual.py`、`crossfit.py`、`audit_residual.py` | [报告](RESIDUAL_IVR_REPORT.md) |
| B 委员会规模 | `run_ensemble_fusion.py`、`ensemble.py` | [报告](ENSEMBLE_SCALE_REPORT.md) |
| C Fixed-U0 | `run_fixed_reference.py`、`analyze_fixed_reference.py` | [报告](FIXED_REFERENCE_LONG_HORIZON_REPORT.md) |
| D 化学与 latent 融合 | `run_ensemble_fusion.py`、`representation_fusion.py` | [报告](REPRESENTATION_FUSION_REPORT.md) |
| E 真实收益与代理 | `run_task_e.py`、`recompute_historical_utility.py`、`replay_learning_proxy.py` | [报告](ACQUISITION_UTILITY_AND_HEADROOM_REPORT.md) |

训练回执、权重、GPU 日志及逐轮数据存于各区 GPFS 项目下的 `numerical_al_v5_comprehensive_20261209/`。EIAS 42111 完成 Hybrid K5/K10 与同卡 K3。42058 续跑 R0–R3 的 seed 157、887、2357，然后执行 Fixed-U0 晚期分叉。反事实重训由 EIAS 先完成队列的卡领取。[初次 EIAS 接续回执](results/live_start/idt_parallel/eias_handoff.json)

IDT 42002 GPU 0 负责完整 Fixed-U0 比较的 seed 157、887、2357；IDT 42038 GPU 0 负责 seed 6101、12203，GPU 1 负责融合 Core-set 与 FL。每张 A800 的五种子复训均逐张量复现，验证 NRMSE 差为零。相同 seed 的 Current-U 和 Fixed-U0 在同一张卡成对运行。[IDT 启动回执](results/live_start/idt_parallel/idt/armed.json) · [IDT 输入审计](IDT_INPUT_AUDIT.md)

12 月 9 日晚加设 IDT 接续队列。三张 A800 在原任务封存后依次领取残差 seed 12203、6101 和三个 Ensemble-IVR 分片。两个转移的残差种子从 L333 重跑 R0–R3，用同卡完成的全轨迹参与汇总。早段 Ensemble-IVR 按 3+2 seeds 分片，中段使用经 552 个文件摘要及五个 CPU 起点重放验证的历史 Random L813 状态。每个窗口内，同一 seed 的 K3/K5/K10 在一张卡上完成。[分片调度](dispatch_idt_rebalance.sh) · [B3 数据与结果](TASK_B3_IDT_RUNBOOK.md) · [残差校验和汇总](merge_residual_shards.py)

12 月 10 日从 IDT 42042 接回两张原 A800。C2 seed 157 沿用原物理 GPU 和经摘要核验的 L1005 断点，两臂均已封存 L1037。残差 seed 12203 也在原卡续跑。已将 C2 其余种子分到 IDT 和 EIAS 的后续队列，保留每个种子的同卡对照。关于当前五卡分工及跨区回执见[计算台账](COMPUTE_LEDGER.json)和[现行队列](dispatch_recovery_20261210.sh)。

两个资源区的存储独立。IDT 原始权重和逐轮工件保存在 `idt_a800_parallel_20261209/`；封存后由 IDT 汇总，工作站在线时校验摘要并送入 EIAS 的 `metrics/final/`。恢复执行时沿用已封存的 GPU、参数和输出路径。每轮增量标签在有序 B32 写回执后使用。[分片汇总](TASK_C_SHARD_MERGE.md) · [跨区摘要同步](mirror_idt_a800_reports.sh)

GPFS 的 `metrics/final/` 收集有终止回执的正式轨迹，生成原始逐轮开发指标、配对 AULC、右截尾预算、严格单因素差分和覆盖。共同状态反事实由 E 自己的完成回执触发分析，额外重复只改变训练初始化与训练随机种子。[轨迹汇总](summarize_runs.py) · [覆盖汇总](summarize_geometry.py) · [终止后收集](finalize_when_sealed.sh)

42058 上每个 seed 在本轮 R0 的 L333 全梯度文件和 L365 重训均精确复现后，可按同一物理设备缓存键复用已封存 V3 row bank。缓存只在 checkpoint 文件与有序 L/U 完全一致时命中，也供同卡 Fixed-U0 使用。[缓存资格与写入器](reuse_gradient_banks.py) · [初期资格回执](results/live_start/metrics/gradient_bank_reuse/)

原 EIAS 完整 Fixed-U0 的候选复用路径保留在历史回执里。当前完整长程在 IDT 按种子分片运行，使用各分片内的同卡配对重训。[复用检查](verify_fixed_reference_control.py) · [原接续记录](results/live_start/shared_tail/fixed_reference_dispatch.json)

两个实际 L525 状态的 CPU 梯度对照显示，seed 887 的 R1–R3 有序 B32 和 Fixed-U0 批次受到设备浮点差异影响。逐行 GPU 缓冲原型的启用条件是空闲物理 GPU 上的整池矩阵、风险分数和有序 B32 通过同卡复算。[原型与资格结果](BUFFERED_ROW_GRADIENT_QUALIFICATION.md)

[阶段结果](RESULTS.md) · [机制分析](MECHANISM_ANALYSIS.md) · [计算台账](COMPUTE_LEDGER.json) · [边界与限制](LIMITATIONS.md) · [后续研究决策](NEXT_STAGE_DECISION.md)
