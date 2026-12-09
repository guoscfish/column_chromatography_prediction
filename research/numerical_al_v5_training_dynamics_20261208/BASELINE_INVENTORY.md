# Numerical V5 历史基线与工件清单

## 代码和证据来源

`main` 与本地 `origin/main` 为 `5f2d3f86ec2e7ed14a599294aad244858d3906d5`；`codex/scientific-active-learning-20261207` 与其本地远端跟踪引用为 `e2fbe3a6618b082d2daa59afea696ef01ae1b668`。逐字节比对确认，工作区的七份必读科学实验合同、裁决、IVR 复核、梯度、线性化、Training-aware 和数值基准文档均与该研究分支版本一致。模型错设研究目录另含本地逐行分析和摘要。另外通过 GitHub 的只读 `git ls-remote` 核验了两个线上分支，返回与上述提交一致。服务器新工件和硬件核验见 [计算计划](COMPUTE_PLAN.md)。[科学实验合同](../scientific_active_learning_agent_20261207/EXPERIMENT_CONTRACT.md) · [科学实验裁决](../scientific_active_learning_agent_20261207/FINAL_DECISION.md) · [模型错设裁决](../model_misspecification_scientific_al_20261207/FINAL_DECISION.md)

## 五 seed 连续重训

| 研究 | 已真实完成的方法与窗口 | 判定和沿用范围 |
| --- | --- | --- |
| V2 的匹配旧 CUDA 轨迹 | Random、Hybrid K3、CW-LCMD，各 5/5，L333–1485 | 公共 L333。Hybrid 对 CW-LCMD 的 L333–429 配对 AULC 差为 −0.0113。该批使用不同历史设备路线。 |
| V2 同一 A100 Stage A | Current-U Gradient-IVR、CW-LCMD、Core-set、Hybrid、Ensemble-IVR、QBC、EMCM-MSE、Random，各 5/5，L333–429 | Gradient-IVR 对 Hybrid 平均 AULC −0.02704，5/5 改善。QBC、Ensemble-IVR、EMCM-MSE 的 AULC 均更高。3090 部分窗口另存，受 CUDA 故障影响，不能当作同一完整运行。 |
| V2 同一 A100 Stage B | Current-U Gradient-IVR、CW-LCMD、Hybrid，各 5/5，Random 自有 L813→909 | 真实的共同来源分叉。IVR 未达到本阶段 4/5 进阶标准，Stage C 原裁决 No-Go。 |
| V3 正式长程 | Current-U Gradient-IVR、Hybrid K3、CW-LCMD、Core-set、Random、Fixed Chemical Coverage 各 5/5，L333–1485 | 首五臂继承相应 V2 A100 L429；Fixed Chemical Coverage 从公共 L333 起步。全窗 IVR 相对 Hybrid 平均 AULC −0.0084，4/5 改善；L1485 NRMSE 0.3303、0.3433，IVR 终点只在 2/5 seed 占优。Fixed Chemical 的全窗 AULC 为 0.5229，Hybrid 为 0.4081。 |
| V4 A/B | Phase A 的 Current-U、Fixed-U0、Core-set、Latent-FL 各 5/5 至 L525。Phase B 在 IVR 来源三臂、Core-set 来源两臂，各 5/5，L813→909 | 五个预定性能/效率配对均未达标。Phase B IVR 来源 FL 节省 83.75% 单臂独立时间，平均终点误差仍增 1.22%，超过 1% 上限。均匀 FL-U 与 FL-Fixed 数学等价，50/50 个冻结状态给出相同有序 B32。Phase D 是另行执行的五个 PureLLM L365 首批重放。 |
| 科学 Agent N0/H2 | Current-U N0 与确定性定量反馈 H2 各 5/5，公共 L333→653 | H2 对 N0 平均配对 AULC +0.124655，平均终点 +0.141695。去掉严格对乘子的八个独立同状态消融配对中改善四次。N0 是正式窗口的首选归档对照。 |
| 历史未匹配设备/方法 | Raw-q50 Gradient-LCMD 五 seed CPU 至 L1485；旧 scalar Kernel-IVR 五 seed CPU 至 L1005；Gaussian EPIG v2 与该研究内 IVR 对照各五 seed 至 L1005 | 标记历史比较。EPIG v2 的真实配对 AULC −0.01527，原概率资格仍未通过。旧 scalar Kernel-IVR 与当前双输出 Current-U 是不同方法。Hybrid/CW-LCMD/Random 在多个设备路线都有完整轨迹，配对只取同时达到合同和硬件资格的路线。 |

[V2 定义、结果和决策](../../studies/active_learning/numerical_al_v2_20261127/METHOD_DEFINITIONS.md) · [V2 实际结果](../../studies/active_learning/numerical_al_v2_20261127/RESULTS.md) · [V2 下一阶段](../../studies/active_learning/numerical_al_v2_20261127/NEXT_STAGE_DECISION.md) · [V3 实际结果](../../studies/active_learning/numerical_al_v3_long_horizon_20261129/reports/sealed_L1485/RESULTS.md) · [V3 续跑裁决](../../studies/active_learning/numerical_al_v3_long_horizon_20261129/NEXT_STAGE_DECISION.md) · [V4 定义](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/METHOD_DEFINITIONS.md) · [V4 配对结果](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/RESULTS.md) · [V4 进阶裁决](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/NEXT_STAGE_DECISION.md) · [N0/H2 逐轮](../scientific_active_learning_agent_20261207/results/n0_h2_l653_42030/per_round.csv) · [EPIG v2](../../studies/active_learning/epig_prediction_oriented_v2_20261117/RESULTS.md) · [更早方法清单](../../studies/active_learning/numerical_al_v2_20261127/HISTORICAL_METHOD_INVENTORY.csv)

## 冻结筛查、负结果与待检验假设

| 证据等级 | 方法或诊断 | V5 可承接的问题 |
| --- | --- | --- |
| 五 seed 首批真实重训，连续资格未进入 | 多分位数损失梯度 Training-aware IVR，在公共 L333、历史 A7/M2 L525 各 5 个配对。独立 4 seed 中 L333 和历史 L525 分别仅 1/4、2/4 改善，平均差 +0.002790、+0.000102 | 旧 N1 保持 Hold。静态梯度替代与有限步 Adam lookahead 是不同干预。历史 A7/M2 L525 与自有 N0 L525 分层。 |
| 真实机制试验 | seed 157 两来源各两批 warm-start，另各有同 L 续训，共六次；另有一次确定性训练重演。线性代理对三组 warm/cold 更新输给零更新。同数据继续优化后 CKA 0.751 和 0.713；L333 两批 warm 与 cold 真实排序反转 | 新增 1/5/20 步 Adam 及 BatchNorm 冻结消融；同数据、同优化起点控制。留存对历史 20 个共同 L333 批次的弱方向余弦 0.350/0.379 与零更新胜出。 |
| 固定参数前向诊断 | 旧 L 加 B32 公共特征后，训练模式旧行 q50 的标准化 RMS 变化 L333 为 0.208/0.207，历史 L525 为 0.090/0.071。eval 模式完全一致 | BatchNorm 路径明确存在。完整冷启动失配的占比仍待消融。 |
| 几何/数值资格 | q50 共享 CountSketch 512/1024/2048；端点白化、raw 和 center/width；浮点与有限差分对照；在两个 seed 157 的 64 候选子池中生产映射的精确目标 regret 0.024% / 0.061% | 整池更新排序和真实收益仍需验证。优先对同一次优化内 checkpoint 和梯度模块做消融。 |
| 冻结状态或辅助概率资格 | K3/K5/K10、经验 Ensemble-IVR 和 singleton Gaussian EPIG、冻结 encoder BLR、EMCM-Quantile、全池秩和 Hybrid、融合表示、R0/R1/R2/R3、相对先验精度 0.25/1/4 | Ensemble-IVR、QBC 和 EMCM-MSE 的真实 V2 短窗另见上表。R0 在 L333 名义 80% 区间覆盖 99.62%；R1–R3 在同早停开发支持的条件联合 NLL 变差，缺独立概率试验和真实选点效果。R1 是各向同性，R2 是端点对角，R3 是端点相关的全局收缩；候选区域特异协方差仍未验证。 |
| 明确停止或未过门槛 | Fixed-U0、简单 FL 几何、固定化学长程、旧 GP/语言表示融合、旧简单 Skip、窄菜单数值/科学六臂 F 修订、H2 确定性合成评分 | 保留原负结果范围。Phase C/E fusion、稀有条件轴可纠偏性、真正的条件去放大和针对 Adam 的动态代理仍缺正式证据。 |
| 有潜力的直接检验 | 同 L 的多 checkpoint 核融合与后验边际融合、固定池合法 reranking、按层梯度分解、由已揭示 prequential 支持构建的工作协方差、严格条件差异的独立失配估计 | 预先绑定固定参考、优化路径和原 cold-start 收益。先验证所选 B32 是否实质变化以及机制是否可复现，再消耗完整拟合。 |
| 旧局部搜索诊断 | 五个 L333 的局部替换使用 CPU 重建 bank，围绕已有 CUDA B32，候选来自两版 PureLLM 所选批次；共 9,696 个受限替换，最优额外风险减量 0.1556% | V5 全 U、固定原目标和顺序替换扫一道，分别用 L333 CPU bank 和自有 L525 归档 CUDA bank；这是一项扩大支持的代理机制检查。 |

[梯度抽样及 CountSketch](../scientific_active_learning_agent_20261207/track_a_numerical/GRADIENT_REPRESENTATION_REPORT.md) · [IVR、模型与优化器复核](../scientific_active_learning_agent_20261207/track_a_numerical/IVR_IMPLEMENTATION_REAUDIT.md) · [线性与真实更新](../scientific_active_learning_agent_20261207/track_a_numerical/LINEARIZATION_PILOT_RESULTS.md) · [旧 Training-aware 定义](../scientific_active_learning_agent_20261207/track_a_numerical/TRAINING_AWARE_ACQUISITION.md) · [独立复验](../scientific_active_learning_agent_20261207/track_a_numerical/NUMERICAL_METHOD_BENCHMARK.md) · [模型错设与可表达性证据](../model_misspecification_scientific_al_20261207/EVIDENCE_INVENTORY.md) · [后验复算](../model_misspecification_scientific_al_20261207/phase1_proxy_reliability/POSTERIOR_REASSESSMENT.md) · [旧替换审计](../purellm_protocol_value_audit_20261205/ivr_report.md)

## 可复用工件和限制

| 工件 | 用途和必验绑定 |
| --- | --- |
| `research/purellm_protocol_value_audit_20261205/l333_frozen_inputs.tar.gz` 及 manifest | 五 seed 共同 L333 checkpoint，内层路径 `rounds/fixed_chemical32-<seed>/round_00/model/best.pt`。其 fit、L/U 和源 checkpoint SHA 同封存 manifest；V4 公共状态历史映射另有回执。该目录下 `cpu_jacobians/seed_<seed>.tar.gz` 有重建的全池 q50 bank，分别绑定 CPU 后端、原尺度、state hash 和有序 L/U。L333 再贪心与历史 CUDA 批相交 27–32 行，CPU 局部机制和 CUDA 历史曲线在报告中分别标识。 |
| V3 忽略目录 `runtime/lease_pause_20261130/v3_resume_bundle.tar.gz` | 本地完整包 2.3 GiB，sha256 `673fcf898004bf177c7a76d119791a3286e1f74d615aafb31a017869a6a8b9e7`，与同目录 sidecar 实测相符。五个 IVR 路线的 L429–653 支持拥有已复核的状态工件。自有 L525 模型路径为 `trajectories_a100/rounds/gradient_ivr32-<seed>/round_06/model/best.pt`，同结点有 L/U、bank、预测、选批和标签揭示回执。L557 后继模型为 `round_07`。这些是独立轮次的最佳权重，有序训练历史 CSV 并未提供同一次训练的 epoch-10/30/80 权重。 |
| V4 `results/round_outputs.tar.gz` 与独立样本预测归档 | 250 个开发状态，200 次已执行拟合的选样、条件响应、训练和验证预测。用于预先匹配历史端点，不读候选真值。源哈希和设备回执与 N0 的共同 L333 核验。 |
| 科学研究 `track_a_numerical/pilot_results` 与模型错设 `results/dev_jacobians` | 四组 warm/cold 开发预测、同 L 继续训练配对、逐行更新与严格条件差；五种 common L333 和 IVR L525 的开发 Jacobian，另有一个历史 A7/M2 L525。仅离线机制进程使用 416 行早停支持的真实端点评分。 |
| V2/A100 经验集成与历史 prequential 记录 | 优先复用同梯度图/特征、同一 ordered L/U 和同训练合同的选前预测。K3/K5/K10 的概率不足和成员敏感性仍成立；V5 若用场景，须重新查同状态绑定、残差幅度及联合端点覆盖。 |

正式对照复用须匹配 canonical ID、有序 L/U、源 checkpoint 或 tensor-state 哈希、训练/RNG/尺度合同以及同任务设备资格。若新设备不能确定性重放，已封存数据限历史比较，正式对照需要同设备重训。任何真实机制诊断使用的历史标签和早停开发集标签与在线选点进程隔离。[V4 硬件资格](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/HARDWARE_COMPATIBILITY.md) · [V2 集成资格](../../studies/active_learning/numerical_al_v2_20261127/NESTED_A100_DIAGNOSTICS.md) · [V3 五 seed 工件绑定](../model_misspecification_scientific_al_20261207/results/gradient_drift/gradient_drift_bindings.csv) · [V4 原始打包和散列](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/RESULTS.md#逐轮预测选样明细与训练记录)
