# 概率代理资格复核

**实际验证（开发集）**。R0 的名义 80% 区间实际覆盖 99.62%，两端点平均宽度分别达 63.17 和 116.35 mL。R1–R3 缩窄区间并降低未条件化联合 NLL，但跨分子条件化后的联合 NLL 恶化。**Hold**。四种设定的独立概率资格与 R1–R3 的真实重训练效能仍缺证据。

## 五个共同 L333 的逐行复算

每个 seed 绑定同一历史 checkpoint 的 SHA-256、tensor-state 散列、有序 L/U 和 L333 端点尺度。L/U 使用已归档的 CPU CountSketch-512，开发行使用本次相同 checkpoint 的 CPU q50 与双端点梯度。R1–R3 的 2×2 矩阵沿用 V4 冻结 L333 数值。一共评分 2,080 条开发行，涵盖 20 个 seed×噪声设定的开发评分，并按 seed 等权。分子组五折只用于跨行条件化，先用其他组观测残差更新线性均值与潜在协方差，再预测留出分子。初始均值和梯度来自曾用这 416 行开发支持早停的模型。逐行误差、宽度、NLL、分组及输入哈希均已留档。 [逐行数据](../results/posterior_L333_per_development_row.csv) · [端点统计](../results/posterior_L333_marginal_by_seed.csv) · [联合统计](../results/posterior_L333_joint_by_seed.csv) · [回执](../results/posterior_reassessment_receipt.json)

| 噪声 | 80% 覆盖 V1/V2 | 95% 覆盖 V1/V2 | 80% 平均宽度 V1/V2（mL） | 边际 NLL V1/V2 | 联合 NLL，条件化前 → 后 |
|---|---:|---:|---:|---:|---:|
| R0 | 99.62% / 99.62% | 99.86% / 99.95% | 63.17 / 116.35 | 1.988 / 1.864 | 3.649 → 2.710 |
| R1 | 86.30% / 87.12% | 93.51% / 92.60% | 15.11 / 29.77 | 1.440 / 1.206 | 2.205 → 11.753 |
| R2 | 86.73% / 83.41% | 93.56% / 90.58% | 15.06 / 27.71 | 1.366 / 1.520 | 2.398 → 14.980 |
| R3 | 86.59% / 82.93% | 93.56% / 90.43% | 14.16 / 25.79 | 1.345 / 1.512 | 2.356 → 15.068 |

NLL 使用固定归一化坐标，联合分数单位为 nat/行。对四种设定，条件化后两个端点的平均标准化 RMSE 均高于原 q50，原始 V1/V2 为 0.753/0.726，R0 条件化为 0.940/0.862。R0 的联合 NLL 下降可与均值误差恶化并存，因为 NLL 同时考核协方差的对数行列式与标准化残差。只更新两端点常数偏置的跨折对照误差为 0.748/0.719。四种潜在方差与绝对残差的 Spearman 区间为 V1 0.456–0.458、V2 0.512–0.514。预测绝对幅度对照分别为 0.521 和 0.486，方差信号的边际解释力随端点而变。V1/V2 经验残差相关均值为 0.774，逐 seed 约为 0.690–0.867。R3 的跨 seed 覆盖跨度尤其大，端点 V1 71.88%–97.84%、V2 67.55%–97.36%。这些覆盖均值不足以给新状态提供校准保证。 [概率诊断图](../figures/posterior_reassessment.pdf)

## 代理排序与概率解释

- 在固定先验精度 P₀ = I 时，仅改变 R 或 Jacobian 全局尺度会改变相对精度。令 J′ = aJ、R′ = bR、P′₀ = (a²/b)P₀ 后，条件参数协方差乘 b/a²，风险与边际增益乘 b，原采集排序保持。非标量 R 另外改变端点方向的相对信息。
- 五个 Gradient-IVR 自有 L333 上，R1/R2/R3 与 R0 的 B32 交集范围为 15–23、16–19、16–19，单点秩相关均值 0.973、0.962、0.961。五个 IVR 自有 L813 上，交集范围是 32–32、24–30、24–30。R1–R3 的变化具有真实选点意义，尚无同批训练证据支持其中一套具有更高真实效能。其 ridge 留出折 encoder 参与过完整 L 的监督训练，残差协方差同时混合系统性偏差、未解释信号、测量变异与表示泄漏。 [逐状态噪声敏感性](../results/posterior_noise_sensitivity_archived.csv) · [V4 残差审计](../../../studies/active_learning/numerical_al_v4_method_improvement_20261202/POSTERIOR_QUALIFICATION.md)
- 小规模原始全网 Jacobian 对照中，五个 L333 的 512 维 Gram 相对误差为 0.059–0.186，IVR 单点秩相关为 0.911–0.989，B32 交集 29–32 个，精确目标下相对 regret 最大 0.208%。1024 和 2048 维的 Gram 中位误差分别为 0.060 和 0.051。该归档使用小规模冷冻参考子集。它限定了投影误差的可能影响，也保留了真实整池 B32 和重训排序的独立问题。 [精确梯度对照](../results/posterior_sketch_exact_comparison.csv)
- Random 自有 L525/L813/L1005 的 R0 名义 80% 覆盖仍为 98.70%–99.28%。平均联合 NLL 的条件化改善由 0.306 降至 0.101、0.055。三个预算的两端点平均条件化 RMSE 仍恶化。RMS 敏感性版本在这些状态中略改善平均 RMSE，覆盖仍高于名义值。Random 来源与后续 IVR 来源分别是不同 checkpoint 和 L/U；这些读数不足以识别学习阶段导致的变化。 [历史边际](../results/posterior_archived_marginal_by_seed.csv) · [历史联合](../results/posterior_archived_joint_by_seed.csv) · [历史跨行](../results/posterior_archived_cross_row_by_seed.csv)

## 五个 IVR 自有 L525 的 R0 补充复算

从 Task B 封存包核对 V4 拟合收据与 V3 采集收据、CUDA bank 的字节摘要、checkpoint 和有序 L/U。沿用各 seed 固定开发支持、端点尺度及本次 CPU 开发梯度。结果如下，五 seed 等权。R1–R3 只在具有相应冻结噪声矩阵的 L333 上复算。

| 指标 | V1 | V2 |
|---|---:|---:|
| 名义 80% 经验覆盖 | 98.89% | 98.94% |
| 80% 平均区间宽度（mL） | 25.81 | 49.51 |
| 标准化 RMSE，跨行条件化前 → 后 | 0.502 → 0.549 | 0.459 → 0.494 |
| 潜在方差与绝对误差 Spearman | 0.324 | 0.398 |

联合 NLL 从 2.444 降到 2.294，双端点残差相关为 0.616。相对 L333，区间缩小，排名相关变弱，均值条件化依旧恶化。L/U、checkpoint、难度与训练均随历史共同改变，因此这两个预算的差异只具有描述性。 [L525 开发逐行结果](../results/posterior_IVR_L525_per_development_row.csv) · [边际](../results/posterior_IVR_L525_marginal_by_seed.csv) · [联合](../results/posterior_IVR_L525_joint_by_seed.csv)

## 概率、采集与真实重训分别验收

**实际验证**。原 R0 开发概率失准，跨行均值的误差增加。R1–R3 的开发区间变窄，同时暴露更差的条件化稳定性。**证据不足**。独立响应支持上的校准、R1–R3 的真实重训排序，以及实验测量噪声的大小。

EPIG 的既有资格采用合法 L333 的三折辅助模型拟合，未取得所有五 seed 的资格。原始 OOF 中 17/20 个模型状态未通过，中心概率区间过覆盖与重尾同时出现，耦合 BLR 的联合 NLL 收益主要来自行内端点。后续 EPIG v2 的五 seed 探索性真实曲线在固定 surrogate 下优于其 IVR 对照，完整窗 AULC 差 −0.01527。这个结果与较早的概率资格结论可以同时成立，两类评估对应不同命题。 [EPIG 原始资格诊断](../../../studies/active_learning/epig_prediction_oriented_20261117/QUALIFICATION_FAILURE_ANALYSIS.md) · [EPIG v2 真实重训](../../../studies/active_learning/epig_prediction_oriented_v2_20261117/NEXT_STAGE_DECISION.md)

既有 GP 与 LLM 表示融合中，监督投影的 Qwen 和融合 90% 观测区间覆盖约 22.8% 和 21.8%，Qwen 冻结表示为 95.4%。将优化上限由 40 增到 200 的四个对照提高训练边际似然，但外样本开发 NLPD 全部恶化。这提供另一种模型依赖的失配。GP 的边际似然、CountSketch 的排序稳定性和训练后的主动学习收益均须分别验收。 [GP 投影/融合机制对照](../../../studies/active_learning/gollum_adaptation_fusion_20261106/PHASE1_GP_DIAGNOSIS.md)

下一次独立概率试验应预先冻结候选矩阵，只从独立响应、完整模型跨拟合或已揭示的 prequential 观测估计噪声代理。用单独的支持评分边际宽度、双端点联合 NLL 和跨行均值 RMSE，随后才在等预算的共同状态检验真实重训收益。当前复算耗时记于 CPU 收据，复用 Phase 2 开发梯度，不新增主模型拟合、API 或封存测试标签读取。 [复算代码](../scripts/audit_posterior.py)
