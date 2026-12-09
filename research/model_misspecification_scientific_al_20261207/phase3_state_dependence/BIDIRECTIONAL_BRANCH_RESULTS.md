# 双向分叉的现有证据

**实际验证（单向）**。两个五 seed 队列均确认从每 seed 同一个 L525 checkpoint 分叉。历史队列的继续臂按已存历史批次同卡重训。Scientific 队列实时继续科学策略，与 IVR 切换比较。**尚未运行（反向）**。现有 IVR 自有轨迹只有继续数值策略的对照，从相同 IVR 状态调用 Scientific PureLLM 的一臂缺失。

| 来源及窗口 | 共同状态比较 | 终点 Combined NRMSE 差（改善 seed） | 局部 AULC 差（改善 seed） |
|---|---|---:|---:|
| 历史 L525→557 | IVR − 历史批次继续 | −0.00651（3/5） | −0.00326（3/5） |
| 历史 L525→653 | IVR − 历史批次继续 | −0.02320（3/5） | −0.01015（3/5） |
| 历史 L525→813 | IVR − 历史批次继续 | −0.01879（4/5） | −0.01432（4/5） |
| 历史 L525→813 | Random − 历史批次继续 | +0.07026（0/5） | +0.03543（0/5） |
| Scientific L525→557 | IVR − Scientific 继续 | −0.00821（4/5） | −0.00410（4/5） |
| Scientific L525→653 | IVR − Scientific 继续 | −0.00792（3/5） | −0.00885（3/5） |

每格为共同起点下的等权 seed 均值。两队列逐 seed 使用固定开发支持，起点状态和协议不同。历史 L813 终点 2357 恶化约 4.57%，超过原合同的 3% 护栏。Scientific 2357 补跑保持独立回执，其 L557 改善 0.03060，到 L653 恶化 0.02018，局部 AULC 仍改善 0.00895。Scientific 887 切换终点改善，局部 AULC 恶化。两例支持保留事前固定的两类读数。 [逐预算轨迹](../results/reuse_stagewise_per_budget.csv) · [逐 seed 配对窗](../results/reuse_stagewise_paired_windows.csv) · [四面板图 D](../figures/historical_stage_and_branch.pdf)

历史 L813 对继续臂，切换后的两个 PE/EA 差值 MAE 分别下降 12.79%、15.80%，样量变化为 +2.27%、+0.19%。Scientific L653 对继续臂，切换后的 PE/EA 差值 MAE 在 V1 降低 0.119 mL，在 V2 增加 0.039 mL。样量两端点变化分别为 +0.010 和 +0.006 mL。Scientific 原四 seed 与五 seed 补跑结果分别封存。 [五 seed 逐轴差](../results/reuse_stagewise_condition_response.csv) · [历史合同 L813 判定](../../../research/llm_numerical_overnight_20261205/results/task_b/L813/decision.json) · [Scientific 2357 独立补跑](../../../research/llm_numerical_revision_stagewise_20261206/SUPPLEMENTAL_2357.md)

历史四臂实际封存 180 主拟合、90 份梯度 bank，API 为零。Scientific 比较在原 Task D 轨迹后新增 35 次 A1 和 20 次 A2 拟合、20 份新 bank。包括首发、修复和技术请求在内的 A/B 合并账本为 65 物理请求，保守占用 68.750326 网关单位。原 2357 L493→525 科学拒绝保留在失败分母，补跑成功单独标记。本次复算无新拟合和 API。 [历史执行回执](../../../research/llm_numerical_overnight_20261205/results/task_b/L813_execution_receipt.json) · [Scientific GPU 台账](../../../research/llm_numerical_revision_stagewise_20261206/results/a/five_seed_with_supplemental_2357/a_gpu_cost.csv) · [Scientific API 台账](../../../research/llm_numerical_revision_stagewise_20261206/results/api/with_supplemental_2357/api_summary.json)

反向科学分支、相同预算的来源交互、相同来源的 L813 起点交互均尚未运行。V4 在 L813 的数值分叉提供可复用数值对照。 [V4 逐轮完整重训](../../../studies/active_learning/numerical_al_v4_method_improvement_20261202/results/per_round.csv)
