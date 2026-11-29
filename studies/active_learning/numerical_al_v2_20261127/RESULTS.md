# Numerical Active Learning V2 中文总报告

截至 2026 年 11 月 27 日，完成了历史源码和归档核查、新数值方法实现、五 seed 的冻结状态重放与本地测试。原实例的 PureLLM 仍占用 GPU。独立 A100 的跨卡复训未通过。新双 3090 的五 seed 资格复训精确复现历史 Random。3090 批次完成 12/25 条窗口后遇到实例 CUDA 故障。11 月 28 日，独立 A100 同卡 Stage A 完成 40/40 条窗口。11 月 29 日完成 Stage B 的 15/15 条窗口及真实集成诊断。新增付费 LLM API 调用 **0 次**，研究方法未提前揭示候选或读取原测试真值。[CUDA 硬件证据](HARDWARE_COMPATIBILITY.md)

## 正式 CUDA 改写了哪些历史结论

15 条完整轨迹、555 个预算点和 540 次合法选批均已核验。每 seed 的 Random、Hybrid 和 CW-LCMD 从字节一致的 L333 checkpoint 和一致 L/U 出发。历史 CPU 或同状态探测中的方法顺序不能直接外推到完整 CUDA 轨迹。正式验证汇总如下，所有值以同一验证 NRMSE 定义和实际 B32 网格计算。[协议核查](PROTOCOL_COMPATIBILITY.md) · [逐点验证轨迹](historical_cuda/stage_a_validation_points.csv)

| 正式 CUDA 方法 | L333–L429 AULC | L429 NRMSE | L333–L1485 AULC | L1485 NRMSE |
| --- | ---: | ---: | ---: | ---: |
| Random | 0.7263 | 0.7169 | 0.5545 | 0.4436 |
| Hybrid | 0.6654 | 0.5752 | 0.4052 | 0.3407 |
| CW-LCMD | 0.6767 | 0.6084 | 0.4204 | 0.3471 |

Hybrid 相对 CW-LCMD 的配对短窗 AULC 差为 −0.0113，5 seed 中 3 个较低。L429 的配对差为 −0.0332，5 个中 4 个较低。L1485 配对差为 −0.0063，5 个中 4 个较低。结果支持以 Hybrid 为下轮较强对照，并保留 CW-LCMD 的机制价值。[配对明细](historical_cuda/stage_a_paired_differences.csv) · [原 CUDA 最终报告](../../../reports/eit_cuda_three_methods_20261124/analysis_final/REPORT.md)

## 哪些问题已确认和修复

LCMD 在全部剩余距离为零时可能将未占用中心当作最大簇，导致函数报错。新版本入口从实际仍有候选的簇中稳定打破平局。旧实现、历史运行合同和冻结结果保持原样。端点变换、受限表示、同状态与顺序实验口径差异、低秩协方差以及 CountSketch 误差均分别归类。目标和代理的局限不自动定性为实现缺陷。[实现审计](IMPLEMENTATION_AUDIT.md) · [方法分类](HISTORICAL_METHOD_INVENTORY.csv)

新增方法包含任意合法 K 的 QBC、独立条件和结构表示、全池组合、广义双输出 IVR、经验集成 IVR、冻结 encoder BLR 以及 MSE 和实际六输出 pinball 混合损失的 EMCM。端点噪声、风险权重、候选和参考空间分别声明。直接精度矩阵重算、PSD、相关噪声、尺度变换、近奇异、重复输入和真实损失梯度均有测试。[方法定义](METHOD_DEFINITIONS.md) · [测试回执](receipts/FOCUSED_TESTS.txt)

## 哪些论文值得迁移

Huang 的下游损失方差下降、Hübotter 的预测参考任务、Ash 的 batch trace 目标，直接对应本项目对比风险目标与 diversity 的需求。最优先的是同一真实 QGeoGNN 后验上比较 QBC、IVR 和 EPIG，以及明确端点权重和参考总体。Rich-BLL 的正式 NTK 投影公式值得在后续独立校准中检验。历史 encoder-BLR、GP surrogate、EPIG v1/v2 已覆盖重复的纯 latent/surrogate 问题。ActiveFusion 支持先做固定表示的冻结覆盖对照。加权 conformal 需要独立校准条件，且主要解决边际预测区间。[文献综述](LITERATURE_REVIEW.md) · [原论文到实现矩阵](PAPER_TO_IMPLEMENTATION_MATRIX.md)

## 哪些后验与数值信号站得住

20 个预定 CUDA Random 状态均已绑定真实权重和 L/U。512D CountSketch 在 80 行精确梯度诊断中虽有约 11% 联合 Gram 相对误差中位数，IVR 排序 Spearman 中位数为 0.981，最大精确目标相对 regret 约 0.21%。真实 K3 经验后验秩恒为 2，IVR、QBC、Gaussian EPIG 的平均固定代理风险降幅分别为 96.66%、96.28%、96.13%，同状态的历史 Hybrid 为 90.06%。K3 下原 Top25% 没有排除全池 IVR B32。

概率资格全部未通过。K3 名义 80% 覆盖实测约 94%–95%，原始 Gradient-IVR 为 99.62%，且全网梯度条件化在五个 seed 均提高了两个端点的预测 RMSE。冻结 latent BLR 的一些开发对照更稳定，完整 encoder 仍没有独立验证。现有数值得分适合做明确标注的探索性代理。[冻结状态诊断](FROZEN_STATE_DIAGNOSTICS.md) · [后验资格](POSTERIOR_QUALIFICATION.md)

已补齐五 seed 在 L525、L813 和 L1005 的 15 个冻结状态诊断。全网梯度和 latent BLR 通过数值重放检查，原始梯度的名义 80% 区间覆盖率仍为 98.70%–99.28%。真实 K3/K5/K10 和三个较晚预算的同状态 K3 联合检查均已完成。[较晚状态报告](LATE_POSTERIOR_DIAGNOSTICS.md)

嵌套 K3/K5/K10 使用固定成员前缀，并完成 15 个较晚预算的真实 K3 和 EMCM-MSE 重放。经验后验、梯度后验和 latent BLR 均保留探索资格。[真实集成与 EMCM 报告](NESTED_A100_DIAGNOSTICS.md)

## 新方法是否改善预测，下一步跑哪两条

**Stage A 已封存 12/25 条窗口，推进判定保持 PENDING。** 五个 QBC、五个 Core-set 和两个 Gradient-IVR 窗口都到达 L429。共接受 36 次新增主模型拟合和 20 次新增辅助成员拟合。在两条受影响的 Gradient-IVR 窗口中，L333 的下一批已封存。两路均在首个新增主拟合的初次前向遇到 CUDA 错误，单次重启又在初始化失败，均无新增拟合回执。原 PureLLM 持续由另一台实例执行。[状态与故障回执](receipts/stage_a_rtx3090/retry_status.txt)

| 方法 | 完整 seed 数 | L333–L429 验证 AULC | L429 NRMSE | 对 Hybrid 配对 AULC 较低 |
| --- | ---: | ---: | ---: | ---: |
| Hybrid | 5 | 0.6654 | 0.5752 | — |
| QBC32 | 5 | 0.6984 | 0.6185 | 1/5 |
| Core-set32 | 5 | 0.6638 | 0.5707 | 2/5 |
| Gradient-IVR | 2 | 0.5988 | 0.5338 | 2/2 |

表末行仅覆盖 seed 157 和 887。它们相对各自 Hybrid 的 AULC 分别降低 0.0289 和 0.0170，L429 误差反而高 0.0158 和 0.0171。Core-set 的均值优势未达到 4/5 一致性门槛。以这两条轨迹无法确定 Gradient-IVR 的五 seed 表现。3090 的 Ensemble-IVR、EMCM-MSE 正式窗口尚未启动。该历史 3090 队列停在 12/25，留存的待运行清单含 39 个正式主拟合与约 40 个辅助拟合。独立 A100 结果与最终长轨迹判定见下文。[当前验证清单](stage_a_status/validation_points.csv) · [配对图](stage_a_status/validation_and_paired_aulc.png) · [逐轮局部响应](stage_a_status/local_response/validation_local_response.csv) · [计算台账](COMPUTE_LEDGER.json)


11 月 28 日在 42095 的 A100 上完成 seed 157 的独立配对。Hybrid 与 Ensemble-IVR 共用冻结的 L333 主模型、L/U 和两个辅助成员，首批 B32 交集为 5，随后各自在 A100 上拟合至 L429。Ensemble-IVR 在 L365 的验证 NRMSE 低 0.00714，L333–L429 验证 AULC 和 L429 NRMSE 分别高 0.04113 和 0.07735。试跑覆盖一个 seed，3090 正式推进判定仍为 PENDING。[逐轮验证点](receipts/a100_sxm_42095/validation_points.csv) · [配对指标](receipts/a100_sxm_42095/paired_metrics.csv)

42095 的同标签复训核查显示，Hybrid seed 157 的 L365 验证 NRMSE 从历史 3090 的 0.82334 变为当前 A100 的 0.81446，绝对差超过预冻的 0.005。随后在 42095 启动同卡 Stage A，五个候选方法和 Random、Hybrid、CW-LCMD 各跑五个种子。两条已封存的 A100 窗口通过复用核查。完整同卡结果见下表。[同标签核查](receipts/a100_stage_a/matched_l365_drift.json) · [同卡运行合同](receipts/a100_stage_a/queue_contract.json)

### A100 同卡 Stage A

11 月 28 日 18:41:50 完成全部 40 条窗口，18:46:18 完成局部响应审计。五个固定 seed 和八个方法共封存 160 个验证点和 120 个 B32，接受 120 次主拟合和 80 次新增辅助拟合。每个 seed 的八臂共用 L333，随后全部在同一 A100 上执行。以下为各 seed 等权均值。

| 方法 | 平均 AULC ↓ | L429 NRMSE ↓ | AULC 改善 seed 数 | L429 改善 seed 数 |
| --- | ---: | ---: | ---: | ---: |
| Gradient-IVR | 0.64681 | 0.55541 | 5/5 | 3/5 |
| CW-LCMD | 0.66752 | 0.59049 | 3/5 | 3/5 |
| Core-set | 0.67130 | 0.57008 | 3/5 | 4/5 |
| Hybrid | 0.67385 | 0.58876 | 0/5 | 0/5 |
| Ensemble-IVR | 0.68802 | 0.63330 | 2/5 | 0/5 |
| QBC | 0.71102 | 0.66536 | 2/5 | 1/5 |
| EMCM-MSE | 0.71597 | 0.65507 | 0/5 | 1/5 |
| Random | 0.72779 | 0.71322 | 0/5 | 0/5 |

Gradient-IVR 达到冻结的 Stage A 推进标准。Gradient-IVR 相对 Hybrid 的平均配对 AULC 差为 -0.02704，L429 NRMSE 差为 -0.03334。Core-set 的两个平均指标均低于 Hybrid，AULC 改善覆盖 3/5 个 seed。以同卡 Random 的平均 L429 NRMSE 0.71322 为标签阈值，Gradient-IVR 有 5/5 个 seed 达到，达到者的首次预算中位数是 333。Stage B 结果和长轨迹判定见下节。[逐 seed 配对](receipts/a100_stage_a/full/paired_metrics.csv) · [验证曲线](receipts/a100_stage_a/full/validation_and_paired_aulc.png) · [筛查判定](receipts/a100_stage_a/full/a100_screening_decision.json)

### A100 同卡 Stage B

11 月 29 日 01:58:48 封存 15/15 条中期窗口，02:03:10 完成局部响应审计。五个 seed 各自从冻结 Random L813 分支，共 60 个验证点、45 次主拟合、30 次辅助拟合，零测试真值读取。以下均值按 seed 等权，Stage A 和 Stage B 使用各自独立的起点。

| 方法 | L813–L909 AULC ↓ | L909 NRMSE ↓ | AULC 低于 Hybrid 的 seed | L909 低于 Hybrid 的 seed |
| --- | ---: | ---: | ---: | ---: |
| Hybrid | 0.48441 | 0.43956 | 0/5 | 0/5 |
| Gradient-IVR | 0.48706 | 0.43062 | 2/5 | 3/5 |
| CW-LCMD | 0.49969 | 0.45081 | 1/5 | 2/5 |

Gradient-IVR 相对 Hybrid 的平均配对 AULC 差为 +0.00265，L909 NRMSE 差为 -0.00894，分别在 2/5 和 3/5 个 seed 改善。相对 CW-LCMD 的两项平均差分别为 -0.01263 和 -0.02019。同卡 Hybrid 的平均 L909 NRMSE 为 0.43956，用作统一标签阈值。Stage C 为 **NO-GO**。平均 AULC 高于 Hybrid，AULC 仅 2/5 个 seed 改善，低于 4/5 门槛。[逐 seed 配对](receipts/a100_stage_b/full/same_card_pairs.csv) · [原始曲线](receipts/a100_stage_b/full/summary/validation_and_paired_aulc.png) · [逐轮成本](receipts/a100_stage_b/full/local_response/window_round_mechanisms.csv) · [推进判定](receipts/a100_stage_b/full/stage_c_proposal.json)

## 哪些信号可用于评估 PureLLM

在五个共同 L333 状态上，20 个已封存批次可以做同状态比较。PureLLM 首批后实际验证 NRMSE 平均下降 0.0774，Hybrid 0.0339，CW-LCMD 0.0431，Random 0.0170。固定化学覆盖的同 seed 四批排序相关中位数为 0.8，latent 与 Ensemble-IVR 为 0.4，Gradient-IVR、EMCM 和 QBC 为 0。每个相关只有四批。固定化学覆盖和严格单因素实验对适合优先核验，梯度与集成风险适合作互补冗余指标。这些历史关联尚不足以配置 LLM critic 或决定融合权重。[PureLLM 同状态机制证据](MECHANISM_ANALYSIS.md)
