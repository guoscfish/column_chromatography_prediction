# 状态特征与策略收益的历史机制

现有共同状态显示策略效果有可研究的差异，主要限制是可靠、可在决策前获得的状态信号不足，以及缺少 N-origin 的双向配对。现有结果尚无法判别 LLM 的选择能力。Scientific L525 的局部 oracle 相对已占优的固定 IVR 在两步和四步分别节省 0.004888、0.005998 AULC；这个空间的大小和分布值得在固定短窗核验。Task D 三步结果受 6101 大幅影响，同五 seed 的状态差异也可能受重叠的开发划分影响。 [历史配对和逐 seed 分母](PHASE0_EXISTING_EVIDENCE.md)

## 信号审计

以共同状态的一步 `Δ AULC = AULC_N − AULC_S` 为目标。仅在同队列同预算内做特征排序。正的 `gain_N − gain_S` 按先验方向应预测负的 Δ。每个一元特征另外做留一 seed 线性回归，阈值固定为 Δ=0，并与同一留出折的训练均值常数比较。缺项或训练方差为零留空，分母逐项记录。其余连续特征没有事前预定的方向，因此列 Spearman、逐 seed 实测 Δ 与留出预测。全部属于探索；共看过多项特征，优胜者不能当作确认性结果。 [原始特征值](evidence/feature_values.csv) · [关联结果](evidence/feature_associations.csv) · [逐折留一 seed](evidence/feature_loso.csv)

| 共同状态 | 信号 | Spearman 与 Δ | 留一 seed 对 / 常数对 | 方向或缺口 |
| --- | --- | ---: | ---: | --- |
| Task D L333 | 完整 IVR 批次 gain 差 | −0.70 | 4/5 vs 3/5 | 正确方向 2/5；157、2357、6101 为反例 |
| V4 L333 | 完整 IVR 批次 gain 差 | +0.10 | 4/5 vs 4/5 | 正确方向 1/5；887、2357、6101、12203 为反例 |
| 历史 L525 | 完整 IVR 批次 gain 差 | −0.80 | 4/5 vs 3/5 | 正确方向 3/5；157、2357 为反例 |
| Task D L333 | latent 均值半径减量差 | −0.50 | 4/5 vs 3/5 | 双批几何统计，只有完成提议后可获得 |
| Task D L333 | 化学均值半径减量差 | −0.50 | 4/5 vs 3/5 | 与起点开发难度的 Spearman 为 −0.60 |
| Task D L333 | 新分子数差 | −0.62 | 4/5 vs 3/5 | 与起点开发难度的 Spearman 为 −0.72 |
| Task D L333 | 批内/已测 strict PE/EA 锚中的批到 L 项 | −0.20 | 3/5 vs 3/5 | 批组支持可解释科学覆盖，未显示选择增益 |
| V4 L333 | 预测高 V1 / V2 q50 选中行数差 | −0.10 / −0.05 | 3/5、2/5 vs 各 4/5 | 协议审计中的两份 B32 顺序摘要与 V4 重训逐 seed 匹配 |
| V4 L333 | 起点 latent P95 / P99 距离 | +0.60 / +0.70 | 4/5、3/5 vs 各 4/5 | 与起点难度分别为 +0.70、+0.90 |
| Scientific L525 | 起点开发 NRMSE，仅事后 | −0.70 | 3/5 vs 4/5 | 主控制器的开发标签边界不允许使用 |
| Scientific L525 | 同状态 S/N 完整 gain、分子及几何差 | — | — | 公开五配对的模型结果完整，S 批的合格同状态代理评分缺失 |

剩余预算在各队列内取常数。把 L333 与 L525 跨队列拟合会同时编码预算、来源、科学协议以及部分硬件差异。Task D 原共状态的起点开发难度本身有 0.80 的排名相关，V2/V1 归一化误差差的留出仅 1/5。开发难度列保留为混杂诊断。已执行 B32 的几何和严格对差需先为两种策略提出候选，属于 Full Proposal 成本；当前 Light State 无法直接获得。V4 的梯度单点分位属于下载依赖真实 bank 的提议诊断，原调查可复用，跨状态覆盖定义仍需冻结。最近 B32 的有符号 prequential 残差、同分子已观测严格对及 M2 假设支持是优先采集的 Light State 候选。归档缺少在所有 S/N 共同起点均具备口径一致且绑定同一时刻的现成摘要，目前没有用这些信号做完整留出评估。 [V4 冻结状态证据](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/FROZEN_STATE_DIAGNOSTICS.md) · [早期同状态数值审计](../purellm_protocol_value_audit_20261205/l333_same_state.md)

## 代理收益与物理证据

原机制汇总的全菜单真实排序同向率分别为 Task D **5/15**、Task C **4/15**（3 对代理并列）、历史 Task B **8/15**。Task D 的 6101 在同一 L333 的完整 gain 顺序为 IVR 7.940899、融合 7.836861、Scientific 6.029945，实际预测学习收益顺序正好相反。最新修订 F 的代理 gain 五个均强于 E，真实 combined NRMSE 仅两个更低，并伴随 V1 平均 RMSE 降低 0.0431 mL、V2 增加 0.0948 mL。严格条件差值改善和全局误差可能分离。Task D 6101 的融合筛选丢失了联合科学审查明确列出的两组互补设计，现有重训没有单独识别哪组点导致具体开发分区的改善。 [原同状态排序和案例](../llm_numerical_revision_stagewise_20261206/MECHANISM.md) · [数值辅助多臂真实重训](../llm_numerical_revision_stagewise_20261206/RESULTS.md)

旧 A7/M2 与简化 A7-baseline 的审计分别记录 31/0 次假设更新、1,385/14 条类型化引用。两者同时存在 Prompt、输出 schema、服务与介入方式差异。已发的 20 个后续请求都保留过上一轮反馈，证据针对实际参与的科学协议。Task D 的 Scientific 版本重新约束逐点目的、证据类型、联合审查与真实反馈。S/N 切换应保留最后一次 S 的推理原文，从 N 的真实揭示和采集前预测构造来源标注的反馈，保持“待检验”与“已支持”证据分开。选择样本的已观测残差仅对应该批采集分布。 [发送协议差异](../purellm_protocol_value_audit_20261205/protocol_report.md) · [假设与反馈记忆](../purellm_protocol_value_audit_20261205/protocol_memory_report.md) · [Task D 冻结科学 Prompt](../llm_numerical_overnight_20261205/SCIENTIFIC_PROMPT.md)

较新的一卡配对诊断进一步支持前瞻验证状态信号。V5 训练感知代理的独立八状态候选 A1/A2 相对 A0 平均差为 +0.01085/+0.00623，均未达到冻结推进标准，L429 新臂未开始。H2 在 seed 157 两个自有起点做了严格对乘子与区域预序误差的 2×2 消融，机制可解释但样本和策略都不同。V4 的共同 L333 同卡比较中，Core-set 在第一步 AULC 胜 IVR 2/5，事后局部 oracle 相对 IVR 节省 0.010660。到两步和六步，同一起点的局部 oracle 节省分别降为 0.003651 和 0.002137。数值池四臂已有长期轨迹和部分同起点证据，在相同预算和不同来源上暂无足够菜单宽度识别稳定条件收益，维持辅助诊断。 [V4 数值辅助诊断](evidence/numerical_only_v4_diagnostic.csv) · [V5 正式短窗判定](../numerical_al_v5_training_dynamics_20261208/PHASE2_SHORT_WINDOW_RESULTS.md) · [H2 实际消融](../scientific_active_learning_agent_20261207/reports/H2_MATCHED_ABLATION.md) · [共同状态证据与反向缺口](../model_misspecification_scientific_al_20261207/phase3_state_dependence/BIDIRECTIONAL_BRANCH_RESULTS.md)
