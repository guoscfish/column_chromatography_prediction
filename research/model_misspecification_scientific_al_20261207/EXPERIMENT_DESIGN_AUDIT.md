# 实验设计审计

本地 main 和本地记录的 origin/main 指向 `5f2d3f86ec2e7ed14a599294aad244858d3906d5`。最新提交已归档 2357 补跑。既有未跟踪 `research/purellm_followup_20261205/` 是 12 月 5 日的资格与协议包，后续实跑以各自更新的封存回执为准。本轮用本地读取得出的最新状态，远端 refs 未重新获取。 [补跑依据](../llm_numerical_revision_stagewise_20261206/SUPPLEMENTAL_2357.md) · [补充协议](../purellm_followup_20261205/README.md)

## LLM-first 单轮、Task C 与 Task D

- 最新 A/B/C/D/E/F 的五个 L333 起点可用于估计固定首轮这一批 B32 的真实收益。E-887 零替换时复用 B 的同序拟合。F 相对 B 平均低 0.004623，3/5 改善，平均相对改善 0.94%。F 相对 E 平均高 0.001212，2/5 改善。各项比较均未通过原先的 1% 和至少四 seed 同向门槛。单轮无法观察修订后的科学反馈、假设状态与下一轮实际选点。 [六臂结果](../llm_numerical_revision_stagewise_20261206/RESULTS.md) · [实际 E/F 请求配对](../llm_numerical_revision_stagewise_20261206/results/b/request_pair_audit.json)
- B 的原提议与 IVR B32 的并集为 59–64 行，E 因候选范围间接获得 IVR 信息。E/F 的比较能估计该限制内提供诊断文本、条件贡献与示例的增量效果。B/E 同时改变额外推理、备选行曝光及修订权。上限八个替换与冻结槽位有利于小扰动比较，无法测试需新增两个备选都在并集之外的联合实验。对物理缺口的无约束发现或重新设计没有对应实验臂。 [冻结合同](../llm_numerical_revision_stagewise_20261206/REVISION_CONTRACT.md) · [实发修订要求](../llm_numerical_revision_stagewise_20261206/REVISION_PROMPT.md)
- D 保护原批显式已核验依赖并搜索最小依赖闭包。E/F 的校验也能保留声明的必要同批关系。自由文本中的互补实验、共享未选择 C 锚或跨多个条件才能排除的科学解释可能落在保护范围之外。Task D seed 6101 的 C 只保留 B 的 9 行，两组自由文本互补提议均缺至少一端。C 的严格 EA 差值两端误差更低，B 的全局误差更低。区域误差贡献可描述，但无等价反事实可定位某一行的因果贡献。 [Task D 分支合同](../llm_numerical_overnight_20261205/TASK_D.md) · [批次与区域诊断](../llm_numerical_revision_stagewise_20261206/MECHANISM.md)
- Task C 在相同槽位、同 B31 和共享锚上实施两种单行替换，共 15 次真实拟合。LLM 行对原 IVR 的终点改善为 5/5，优于确定性匹配行 4/5，均差只有 0.003265，且存在 latent 尾部不平衡与 seed 157 的反向案例。这个实验可度量特定已筛选替换的效果。它没有把供选信息及提议生成成本随机化，无法估计一般性的 LLM 知识增量。 [批次与资格](../llm_numerical_overnight_20261205/task_c_batches.json) · [真实重训报告](../llm_numerical_overnight_20261205/TASK_C.md)

## 阶段切换

历史 Task B 的切换起点由已有曲线选为 L525。历史继续、切换 IVR、切换 Random 可在每 seed 的真实 A7/M2 起点比较。自有 IVR 用其自己的 L525，能描述完整路径。继续臂回放历史后缀，其中有外部干预，重放不会产生新 PureLLM 决策。目标卡的推理资格通过，后续为同卡训练。历史发布审计分辨了至少 24 个实质性外部内容介入轮和 887 R3 的通用 Prompt 重发。源协议、人工轨迹及状态组成都与 Scientific PureLLM 不同。 [Task B 资格](../llm_numerical_overnight_20261205/TASK_B_RUN.md) · [历史介入](../../reports/PURELLM_A7_EXTERNAL_INTERVENTION_AUDIT_20261130.md)

新版 A1/A2 从各自相同的新版科学 L525 开始。四轮局部 AULC 与 L653 终点，切换各改善 3/5，两个胜出 seed 集合不同。2357 的初次科学拒绝与补跑后实际不同路径都应保留。L525 历史和新版共享 L333，但四个可核对 seed 的新增 192 行仅共享 92–113 行。两项 L525 实验都缺 IVR-origin → Scientific PureLLM 的同源反向分叉，也没有多个就绪预算的五 seed 双向对照。现有完整 Scientific PureLLM 同期证据延伸到 L653，后续历史比较继续按历史路径报告。 [A 运行合同](../llm_numerical_revision_stagewise_20261206/A_RUN_CONTRACT.md) · [索引差异](../llm_numerical_revision_stagewise_20261206/mechanism/l525_state_overlap.json) · [五组最新配对](../llm_numerical_revision_stagewise_20261206/SUPPLEMENTAL_2357.md)

## Gradient-IVR 的四层验证

1. **数值实现。** 两端点共用 512 维 CountSketch 哈希与符号，产出 (2\times512) 的 q50 参数 Jacobian，再按固定 L333 V1/V2 尺度除。(P_0=I)、每行 (R=I_2)、风险权重 (W=I_2/2)。加入一行用秩二 Woodbury 更新，完整批可直接按 (P_B=P_L+J_B^\top J_B) 求逆验证。每步参考固定为选前 Current-U，完整 gain 一般不等于 32 个 singleton gain 之和。生产贪心、直接重算及小矩阵测试通过的范围见原收据。 [实际梯度实现](../../studies/active_learning/numerical_al_v2_20261127/gradients.py) · [后验实现](../../studies/active_learning/numerical_al_v2_20261127/posterior.py) · [方法定义](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/METHOD_DEFINITIONS.md)
2. **概率假设。** 线性化中心在选前已拟合的 checkpoint。单位先验与单位噪声是工作模型标度。绝对覆盖、跨行条件化和残差相关性必须单独核查。真实主模型用原单位多项损失和早停重新优化，其参数和表示可变。 [后验资格](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/POSTERIOR_QUALIFICATION.md) · [训练合同](../../studies/active_learning/numerical_al_v2_20261127/PROTOCOL_COMPATIBILITY.md)
3. **排序。** 需在同一 checkpoint、L/U、参考和尺度下比较真实已执行批次。Current-U 的模型风险可以与固定开发误差偏离，选择前无法使用未揭示的新增观测残差。已揭示残差只用于事后检验线性更新。
4. **真实效能。** Gradient-IVR 早期已超过 Random 的开发轨迹可与局部代理逆序并存。真实效能要依赖预算匹配重训、全种子汇总和窗口预指定。固定 U0 在 V4 的短窗有真实对照，未达到推进标准，仍缺固定部署分布的独立结果。 [V4 分叉结果](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/RESULTS.md) · [参考变化机制](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/FIXED_REFERENCE_IVR_MECHANISM.md)

## 处理决定

| 决定 | 对象 |
|---|---|
| 保留 | B32、原模型及尺度、冻结支持、同状态真重训、真实批次和失败回执。保留 Current-U IVR 为比较基线。 |
| 修订 | 把阶段固定切换改为双向共同起点问题。把新科学提议、候选曝光、额外复核、数值诊断和闭环记忆作为不同干预。 |
| 暂停 | 六臂长程、直接启动 Phase 3 双向 API、R1–R3 正式采集和进一步架构试错。 |
| 废弃当前解释 | 用不同来源同预算做共同状态反事实。用修订负结果否定 LLM 全部科学价值。用代理正确实现或单轮局部效果证明全程优越。 |
