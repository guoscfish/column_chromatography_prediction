# 最终裁决

**Revise。** Gradient-IVR 继续作为强基线。当前研究应转向同状态、同批观测下代理为何错判真实重训，以及目标轴是否能由新增数据纠偏。现有证据足以定位实际错判，仍欠缺把错判分配给单个机制的控制实验。

| 问题 | 证据状态与回答 |
|---|---|
| 1. 哪些设定根本不合理？ | **实际验证。** 同预算异来源的反事实缺资格，六臂并集让自我复核间接看见 IVR 入选候选，且单轮最多修改八行。历史继续含人工干预，开发集兼作早停、诊断和方法选择。应把批次曝光、额外复核、全过程记忆和目标支持分别冻结。 [设计](EXPERIMENT_DESIGN_AUDIT.md) |
| 2. IVR 数学是否正确？ | **实际验证。** 规定的双端点、单位尺度、高斯协方差减量通过直接 Cholesky 对照与数值回归测试。高 IVR gain 可对应低或负真实收益；六组同状态比较有 34 同向、40 反向、1 代理并列。冻结线性 R0 用真实批次残差，在 V4 L333 的 20 个不同 B32 上全部输给零更新的函数变化预测。 [共同批次](phase1_proxy_reliability/PROXY_RELIABILITY_REPORT.md) · [线性化](phase1_proxy_reliability/LINEARIZATION_AUDIT.md) |
| 3. 哪种失配先查？ | **部分支持。** 优先区分固定 Jacobian/完整重训的均值更新失配与似然失配。R0 的 80% 开发区间覆盖 99.62%，R1–R3 缩窄区间却破坏跨行条件化。单换成开发 X 参考在已有 L333 批次上不足以修复排序；L813 的真实比较仍显示逆序。遗漏输入轴有严格表达边界，已编码上样量的纠偏性另验。 [后验](phase1_proxy_reliability/POSTERIOR_REASSESSMENT.md) · [竞争假设](phase1_proxy_reliability/COMPETING_HYPOTHESES_DECISION.md) |
| 4. 早晚差异来自什么？ | **证据不足。** IVR 前段已经优于 Random，历史 PureLLM 在 L333–525 略领先，L525–1005 的累计优势转向 IVR，L1005–1485 的历史 PureLLM 平均单批改善仍略高。候选新分子探索、初始误差、硬件和路径都不同。新版 A1/A2 五 seed L653 配对切换差为 −0.007920，三组改善。V3 L429–653 的整体核稳定性没有单调提高。 [阶段曲线](phase1_proxy_reliability/STAGE_DEPENDENCE_REPORT.md) · [核复算](phase1_proxy_reliability/GRADIENT_STABILITY.md) |
| 5. 有可纠正盲区吗？ | **部分支持。** 当前样品量差值幅度被显著压缩，多个严格开发对表现出高误差与低代理方差。对上样溶剂体积仅一个严格开发对的现象不能推广。相同模型输入的流速和纯度差异属于表达边界。L333 七个同分子、相近剂量跨度的匹配均缺已观测严格样品量对。L525 的五个 IVR 自有状态无组合通过联合匹配约束，两个预算的合格批次均为零。**尚未运行**新增匹配数据纠偏验证。 [物理](phase2_model_blind_spots/PHYSICAL_RESPONSE_AUDIT.md) · [盲区](phase2_model_blind_spots/MODEL_BLIND_SPOT_REPORT.md) |
| 6. LLM 能识别额外科学信息吗？ | **部分支持。** 有核验的历史科学假设被实测反驳并进入记忆。科学提议能指出条件对与互补设计。低方差已测锚覆盖中历史 LLM、新版 LLM、Random、IVR 分别为 3、12、18、0 / 160，说明选择行为有差异。未观察到足以归因于 LLM 独立知识的纠偏重训增量。 [科学理由与规则](phase2_model_blind_spots/LLM_SCIENTIFIC_VALUE_REPORT.md) |
| 7. 简单规则可替代 LLM 吗？ | **证据不足。** Task C 中确定性同轴替换也取得有竞争力的真实收益，LLM 匹配优势平均仅 0.003265。简单已测锚、条件和覆盖规则可解释部分选择差异。仍需等候选信息的规则组和真实重训。 [匹配对照](phase2_model_blind_spots/MATCHED_COUNTERFACTUAL_RESULTS.md) |
| 8. 局部物理改善能提升全局 Row 吗？ | **部分支持。** Task C 特定联合设计的两类指标同时改善。Task D seed 6101 的 Numerical-first 对严格 PE/EA 两端点差值误差更优，PureLLM 的全局误差更低。局部响应的因果传递和上样轴全局收益仍无定向配对证据。 [批次机制](../llm_numerical_revision_stagewise_20261206/MECHANISM.md) · [匹配结果](phase2_model_blind_spots/MATCHED_COUNTERFACTUAL_RESULTS.md) |
| 9. 六组单轮负结果说明什么？ | **已否定。** 在 59–64 个候选、至多八处替换、固定一轮的协议中，F 未达到预先的实用改善门槛。F 的全批代理 gain 五 seed 均高于 E，真实 NRMSE 仅两 seed 更低。跨轮假设修订、开放候选和独立 LLM 贡献仍需他组检验。 [单轮执行](../llm_numerical_revision_stagewise_20261206/RESULTS.md) |
| 10. 有统一方法值得做吗？ | **证据不足，Hold。** 以可验证差值和固定目标分布定义约束的失配识别与预测设计具有明确数学目标。缺可纠正性和跨分子转移证据。Contrast-IVR 在近同 Jacobian 的盲区会同时给出低方差，需独立的差异观测。 [推导](phase4_method_development/METHOD_FEASIBILITY.md) |
| 11. 潜在创新在哪里？ | **部分支持。** 模型差异 BED、目标导向 trace 风险与 LLM 假设闭环已有文献。可能的贡献是用同起点真实深模型重训定位“低代理、可纠正”的条件响应失配，并在强规则对照下证明可迁移的选择价值。 [文献](literature/LITERATURE_MATRIX.md) |
| 12. 最小下一步是什么？ | **尚未运行。** 先用两个可审计状态的两批已执行观测，做 warm-start 与同数据训练波动控制，首批上限 6 次主拟合，零新 API。若缺第二批真实逐行预测，优先回收已有工件。当前两个预算均无合格样品量替换。匹配纠偏保持 Hold。若未来找到同时有选前观测和独立开发轴支持的候选状态，再考虑最多两对匹配批次，含复验的总上限为 16 次。 [计算分母和推进条件](configs/minimum_counterfactual_pilot.json) |

## 推进状态

- **Go**。保存 Current-U IVR 与历史真实重训基准。保持同状态批次 gain 对照、已揭示的真实残差、物理约束与跨分子证据在同一个研究单元。
- **Revise**。把 warm start、同数据波动、固定参考和 R 资格用作可区分的控制。以短窗和来源交互估计阶段性，逐轮固定合法的决策输入。
- **Hold**。新增 GPU、Phase 3 反向分叉、独立后验概率试验、盲区局部真实反事实、方法上线及 Phase 5 闭环。最小试验需对应设备资格与资源授权。没有可用于正式确认的开发未接触标签支持。
- **No-Go**。沿用旧六臂直接扩展长程、以固定 L525 为策略默认切换规则，或为了提升单轮开发曲线组合更多分数。停止已失败的简单 Skip 及未资格化的旧语言 GP 方案的正式扩展。
