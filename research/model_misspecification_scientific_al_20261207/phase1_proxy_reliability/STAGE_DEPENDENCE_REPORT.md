# 完整历史轨迹与阶段依赖

**实际验证（归档轨迹）**。早期 Gradient-IVR 明显优于 Random，历史 A7/M2 PureLLM 在 L333–525 略优于 IVR，IVR 在 L525–1005 获得累计优势，历史 PureLLM 在 L1005–1485 的平均每批改善仍略高于 IVR。**证据不足**。现有曲线无法识别模型成熟度驱动的策略切换效应。

## 学习曲线、标签预算与分母

本次从正式 V3 的开发预测指标和历史 A7/M2 Git 归档重新计算 7 种策略×5 seed 的 1,295 个预算点、1,260 次 B32 过渡。每个 seed 的七条路径从同一 L333 checkpoint 出发。采用以预算宽度标准化的梯形 AULC，与 V3 归档共同窗口复算一致。每批平均改善用窗口起点 NRMSE 减终点 NRMSE 后除以批数。下表每格按五 seed 等权，其余方法、逐端点 RMSE、平方 NRMSE 降幅和逐预算数据均见输出。 [逐预算指标](../results/history_development_per_budget.csv) · [逐 seed 窗口](../results/history_stage_by_seed.csv) · [多面板图](../figures/historical_stage_and_branch.pdf)

| 开发窗 | 历史 PureLLM 每 B32 改善 | Gradient-IVR 每 B32 改善 | Random 每 B32 改善 | AULC（PureLLM / IVR / Random） |
|---|---:|---:|---:|---:|
| L333–525 | 0.04605 | 0.04311 | 0.01181 | 0.57879 / 0.58104 / 0.70791 |
| L525–813 | 0.01052 | 0.01351 | 0.01246 | 0.40960 / 0.40686 / 0.61248 |
| L813–1005 | 0.00111 | 0.00201 | 0.00749 | 0.36882 / 0.35546 / 0.52431 |
| L1005–1485 | 0.00161 | 0.00122 | 0.00448 | 0.35299 / 0.34065 / 0.47083 |
| L333–1485 | 0.01116 | 0.01141 | 0.00820 | 0.40741 / 0.39974 / 0.55467 |

L1485 末端 NRMSE 中，IVR、历史 PureLLM、Hybrid、Core-set、CW-LCMD、固定化学策略、Random 依次为 0.33033、0.33914、0.34332、0.34894、0.35928、0.42492、0.44583。至 0.55 首次观测达标的中位预算为 IVR 461、历史 PureLLM 461、Random 685，三个方法各 5/5 达标。至 0.45 为 621、589、941，Random 仅 3/5 达标，中位数 941 只描述达标 seed。曲线可反弹，此处只计第一次观测穿越。开发集和五种子为探索性支持，配对过渡和同一分子的行不可充当独立重复。 [阈值逐 seed 与截尾](../results/history_threshold_crossings.csv)

## 竞争性解释

1. **实际验证（机会耗尽）**。从 V2 早期实际批次、V3 逐轮 canonical ID 和历史 A7/M2 的正式接受记录逐行重建 U。五种子初始平均 583 个候选行来自未标注分子。历史 PureLLM 在 L525 剩 14.6 行、L813 为 0 行，IVR 分别余 259 和 63.8。旧 PureLLM 的每 B32 新分子数随阶段从 8.07 降至 0.11、0、0，已标注分子上的 PE/EA 对数从 25.10 增至 44.76、57.37、61.43，样量对从 4.63 增至 14.38、19.90、22.55，上样溶剂体积对仍罕见。候选范围随轨迹变化具有直接证据，其对相对收益差的因果份额尚待反向分叉。 [逐状态 U 及完整 B32](../results/history_candidate_support.csv) · [逐轮条件偏好](../results/history_state_diagnostics.csv)
2. **部分支持（难度与误差空间）**。窗口内按 seed 计算，开发 NRMSE 与下一批绝对改善的 Spearman 中位数在 IVR 四窗依次为 0.714、0.467、0.771、0.393，历史 PureLLM 为 0.429、0.333、0.600、0.443。两者共用选前误差项，存在算术耦合和回归均值的可能。旧 PureLLM 的上一授权批次 V1/V2 选前预测 MAE 从早期 8.86/17.11 mL 降至后期 1.37/2.12 mL，该批次由策略选择，支持“已选择支持上的难度在变”。 [逐 seed 指标关联](../results/history_within_seed_associations.csv)
3. **证据不足（后期代理更可靠）**。IVR 自有已归档 B32 的代理相对风险减量与真实下一步收益的 seed 内中位 Spearman 在 L525–813、L813–1005、L1005–1485 依次为 0.183、0.257、0.014。每条记录是单条轨迹上不同状态的一批，混合了 U、checkpoint 和剩余难度。独立对齐的固定共同 U 256 行上，V3 L429→461、L525→557、L621→653 的相邻 Gradient-IVR Jacobian Gram CKA 中位数约为 0.870、0.875、0.845，latent CKA 对应 0.928、0.967、0.970。观测窗内 latent 与梯度稳定性可以分离。 [相邻梯度/表示稳定性](../results/gradient_drift/) · [同一状态不同批次证据](PROXY_RELIABILITY_REPORT.md)
4. **实际验证（分布改变）**。IVR 的 U 对 U0 的分子边际总变差均值从 L525 的 0.0345 增至 L1229 的 0.1113 和 L1485 的 0.1431。到 L1485，历史 PureLLM 和 Random 分别为 0.2181 和 0.0815。V4 的 Fixed-U0 在 L525 五 seed B32 完全匹配，在 L1229 中位交集为 15，存在错配潜力。U0 与开发目标对应不同参照，真实固定开发目标收益尚须同状态验证。 [重建支持表](../results/history_candidate_support_equal_seed.csv) · [历史固定 U0 分析](../../../studies/active_learning/numerical_al_v4_method_improvement_20261202/FIXED_REFERENCE_IVR_MECHANISM.md)
5. **实际验证（历史执行差异）**。历史 A7/M2 至少 24/180 轮有内容介入。L333–525 的 30 个正式 B32 全在 RTX 3090 拟合，L1005–1485 的 75 个 B32 中 59 个来自 A100-SXM4、1 个 A100 PCIe、15 个 RTX 3090。历史 Task B 同卡重放能控制 handoff 后的拟合设备，原 A7 历史批次及其人工介入保留。新版 Scientific PureLLM 与 A7/M2 使用不同协议，并仅有完整五 seed L653。 [介入审计](../../../reports/PURELLM_A7_EXTERNAL_INTERVENTION_AUDIT_20261130.md) · [新版阶段报告](../../../research/llm_numerical_revision_stagewise_20261206/SUPPLEMENTAL_2357.md)

当前优先固定共同状态继续研究批次代理失配，并保留候选机会耗尽、剩余误差与历史路径三个解释。L525 作为已有实证锚保留，固定预算自适应规则保持 Hold。复算约 5.8 CPU 秒，新增训练、API 和封存测试标签读取均为零。 [复算代码](../scripts/audit_trajectories.py) · [输入散列与计算收据](../results/trajectory_audit_receipt.json)
