# 执行摘要

**研究决策为 Revise。** Gradient-IVR 在 4g Row-level 是有样本效率的数值基线，但在相同冻结 QGeoGNN 状态下，完整后验方差减量经常给实际 B32 重训收益排出相反顺序。最高价值的问题是这种差异是否来自模型的实际更新机制，以及新增严格科学对照是否能纠正当前模型在已编码条件轴的过度平坦响应。

- **代理结果的现实差距。** 复核 40 个 seed×状态分组中的 135 个已完成决策转移，其中 110 有同状态的完整 Current-U 代理 gain。最新六臂 75 个非独立方法对中，34 对同向、40 对反向、一对并列。V4 L813 的 IVR 来源状态中，Current-U 相对 Fixed-U0 的本目标 gain 五组更大，真实首批收益只有一组更高。 [完整报告和逐状态排序](phase1_proxy_reliability/PROXY_RELIABILITY_REPORT.md)
- **局部更新及概率资格。** 固定 R0 和 Jacobian，实际用已注册 B32 的观测残差更新后验均值。V4 L333 五种子各四个不同 B32，共 20 批的预测变化全部比零更新更偏离真实重训。用 Task D seed 6101 的实际批次验证时，将 Current-U 替为固定开发 X 也保留纯 LLM 与 IVR 的主要逆序。L525 的两个单种子状态结果一正一负。R0 的 80% 区间实际覆盖 99.62%，R1–R3 的边际改善伴随严重的跨行条件预测恶化。改变参考总体或噪声尺度均有明确影响，现有证据尚无法区分各机制的因果份额。 [线性化](phase1_proxy_reliability/LINEARIZATION_AUDIT.md) · [概率复核](phase1_proxy_reliability/POSTERIOR_REASSESSMENT.md)
- **物理与 LLM。** 样品量在已编码输入中，逐分子平均的条件差值幅度仍远小于实测，部分差值落入低方差高误差区域。加载溶剂体积和类别的开发支持很少。在五个 L333 状态筛查了约 310 万种匹配组合，得到 7 个同分子、相近剂量跨度的匹配，均缺已观测的严格剂量对照。以相同门槛复查 IVR 自有 L525 的 791 万个组合，零组合通过代理代价、覆盖和预测约束。两个预算的合格纠偏批次均为 0。LLM 有可核实的科学否证及后续记忆实例，已观测条件锚和随机对照也能覆盖低代理区域。原六臂的数值诊断没有达到预设的首批改进门槛。 [物理](phase2_model_blind_spots/PHYSICAL_RESPONSE_AUDIT.md) · [LLM](phase2_model_blind_spots/LLM_SCIENTIFIC_VALUE_REPORT.md)
- **状态效应。** 已复算 35 条历史轨迹和 35 个实际相邻重训核对。真实收益和候选的新分子机会均随路径变化，Jacobian 核稳定性没有单调增加。新版切换在五个同起点 L525–653 的配对中平均终点改善 0.00792，3/5 方向一致。尚缺 IVR 来源的反向 Scientific PureLLM 分叉。 [阶段](phase1_proxy_reliability/STAGE_DEPENDENCE_REPORT.md) · [双向分叉](phase3_state_dependence/BIDIRECTIONAL_BRANCH_RESULTS.md)

本轮完成本地可核对的零新增训练审计，新增付费 API、GPU 主拟合、封存测试标签访问均为零。局部推论来自既有五种子的开发结果。正式确认需独立支持。首个 GPU pilot 以两个状态的 warm-start、真实 full-retrain 工件和重复拟合控制比较现有方法，计划上限 6 次主拟合。当前处于授权与工件资格核查前的 Hold。 [最终 12 项回答](FINAL_DECISION.md) · [计算分母](configs/minimum_counterfactual_pilot.json)
