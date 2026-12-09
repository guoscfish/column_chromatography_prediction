# Numerical Active Learning V5

重心是 QGeoGNN 数值采集对真实冷启动重训收益的估计。正式窗口为同源五 seed L333–L653，Batch size 32，沿用原训练合同和端点尺度。夜间 EIT 已完成五 seed、两状态的 10 个冻结菜单。轨迹融合均未通过进入连续 L429 的预登记门槛。离线证据已完成五 seed 有限步 Adam、两个全池分层状态、十个全池固定目标优化状态及历史严格条件差值复算。

| 内容 | 工件 |
|---|---|
| 研究依据 | [基线清单](BASELINE_INVENTORY.md) · [文献与方法矩阵](LITERATURE_AND_METHOD_MATRIX.md) · [竞争假设](RESEARCH_HYPOTHESES.md) |
| 冻结方法 | [方法定义](METHOD_DEFINITIONS.md) · [配置](FROZEN_CONFIG.json) · [推进门槛](CONTINUATION_GATE.json) · [实现审计](IMPLEMENTATION_AUDIT.md) |
| EIT | [资源与队列](COMPUTE_PLAN.md) · [执行进展](PROGRESS.md) · [计算台账](COMPUTE_LEDGER.json) |
| 数据与图 | [归档对照](ARCHIVED_CONTROLS.md) · [机制](MECHANISM_ANALYSIS.md) · [分层](LAYERWISE_RESULTS.md) · [批优化](BATCH_REOPTIMIZATION.md) · [错设](MISSPECIFICATION_ANALYSIS.md) |
| L525 后续优化 | [条件差值与场景重排序的真实试验](FOLLOWUP_TRIAL.md) |
| 本轮结果 | [Phase 1](PHASE1_FROZEN_STATE_RESULTS.md) · [Phase 2](PHASE2_SHORT_WINDOW_RESULTS.md) · [最终结果](FINAL_RESULTS.md) · [裁决](NEXT_STAGE_DECISION.md) |

## 复现

在仓库根目录用科学环境 Python 执行下列命令。GPU 入口在获得现有物理锁并核对硬件收据后才执行，输出仅写入 V5 独立 GPFS 目录。原忙碌任务优先。初始与加速部署的 SSH 命令在相应 launcher 中。原始 GPU checkpoint、梯度、训练日志、选点和揭示回执留在 GPFS。已同步的小型收据、预测及图表保存在 results。

~~~bash
python -m pytest -q research/numerical_al_v5_training_dynamics_20261208/test_selectors.py
python -m research.numerical_al_v5_training_dynamics_20261208.offline_adam \
  --output research/numerical_al_v5_training_dynamics_20261208/results/adam \
  --seeds 157 887 2357 6101 12203
python -m research.numerical_al_v5_training_dynamics_20261208.analyze_adam
python -m research.numerical_al_v5_training_dynamics_20261208.prequential_qualification
python -m research.numerical_al_v5_training_dynamics_20261208.report_phase1 \
  --mirrored-phase1 research/numerical_al_v5_training_dynamics_20261208/results/phase1_fast_DaCCU6 \
  --output research/numerical_al_v5_training_dynamics_20261208/results/phase1_analysis
python -m research.numerical_al_v5_training_dynamics_20261208.shrinkage_batch_type_sensitivity
~~~

[工件校验摘要](SHA256SUMS)

## Git 归档

此分支附带研究源码、冻结配置、配对结果、验证预测和复现所需的紧凑输入。运行日志、PID、模型权重和全池轨迹梯度保留在原本机或 GPFS。仓库内的 SHA256SUMS 校验本分支收录的文件。原始 EIT 工件及校验清单见各轮的传输回执。
