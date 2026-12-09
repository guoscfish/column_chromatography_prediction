# 模型失配与科学主动学习

4g Row-level QGeoGNN-V2，2026-12-07。输入代码基准为 main 的 `5f2d3f86ec2e7ed14a599294aad244858d3906d5`。本轮是已有真实重训的离线研究及 CPU Jacobian 定向补算。

## 阅读入口

| 研究问题 | 文档 |
|---|---|
| 主要发现、12 项判断及下一步 | [执行摘要](EXECUTIVE_SUMMARY.md) · [最终裁决](FINAL_DECISION.md) |
| 数据、设计、证据资格 | [研究问题](RESEARCH_QUESTION.md) · [设计审计](EXPERIMENT_DESIGN_AUDIT.md) · [数据评价](DATA_AND_EVALUATION_AUDIT.md) · [证据清单](EVIDENCE_INVENTORY.md) |
| 代理、真实重训和阶段机制 | [代理可靠性](phase1_proxy_reliability/PROXY_RELIABILITY_REPORT.md) · [线性更新](phase1_proxy_reliability/LINEARIZATION_AUDIT.md) · [梯度稳定性](phase1_proxy_reliability/GRADIENT_STABILITY.md) · [后验](phase1_proxy_reliability/POSTERIOR_REASSESSMENT.md) · [阶段依赖](phase1_proxy_reliability/STAGE_DEPENDENCE_REPORT.md) · [假设裁决](phase1_proxy_reliability/COMPETING_HYPOTHESES_DECISION.md) |
| 物理响应与 LLM | [条件响应](phase2_model_blind_spots/PHYSICAL_RESPONSE_AUDIT.md) · [模型盲区](phase2_model_blind_spots/MODEL_BLIND_SPOT_REPORT.md) · [LLM 独立价值](phase2_model_blind_spots/LLM_SCIENTIFIC_VALUE_REPORT.md) · [匹配反事实](phase2_model_blind_spots/MATCHED_COUNTERFACTUAL_RESULTS.md) · [受控失配](phase2_model_blind_spots/MODEL_MISSPECIFICATION_DECISION.md) |
| 双向状态研究 | [设计](phase3_state_dependence/STATE_DEPENDENCE_DESIGN.md) · [已有分叉](phase3_state_dependence/BIDIRECTIONAL_BRANCH_RESULTS.md) · [状态变量](phase3_state_dependence/STATE_VARIABLE_ANALYSIS.md) · [可行性](phase3_state_dependence/ADAPTIVE_GUIDANCE_FEASIBILITY.md) |
| 条件推进 | [方法推导](phase4_method_development/METHOD_FEASIBILITY.md) · [文献对照](literature/LITERATURE_MATRIX.md) · [多轮设计](phase5_closed_loop/SHORT_WINDOW_DESIGN.md) · [最小 GPU pilot](configs/minimum_counterfactual_pilot.json) |
| 复算记录 | [执行清单](RUN_MANIFEST.json) · [计算台账](COMPUTE_LEDGER.json) · [数值回归测试](tests/numerical_regression.txt) |

## 复现

命令从仓库根目录执行，使用现有 Conda `fish` 环境。内部报告列出分析脚本的参数。归档数据与源代码继续位于原路径。新计算的 11 份 CPU Jacobian 与预测保存在 [逐状态数组](results/dev_jacobians/)，内容仅含合法预测、特征导数、尺度及行标识。旧执行工件以路径和散列登记，临时缓存消失时需要从相应只读归档恢复。

```sh
module=research.model_misspecification_scientific_al_20261207.scripts
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 KMP_DUPLICATE_LIB_OK=TRUE
export MPLCONFIGDIR=/private/tmp/model-misspec-mpl
python -m "$module.audit_data"
python -m "$module.extract_v3_drift_inputs" \
  --archive studies/active_learning/numerical_al_v3_long_horizon_20261129/runtime/lease_pause_20261130/v3_resume_bundle.tar.gz \
  --output /private/tmp/model-misspec-v3-replay
python -m "$module.audit_gradient_drift" --inputs /private/tmp/model-misspec-v3-replay
```

结果保留逐 seed 或逐样本的开发证据和图表。开发分割早停复用、跨 seed 重合、已发布历史人工介入、候选支持稀疏和缺失运行工件分别限制解释。需要新增实验的机制命题在决策表中标记为 Hold 或尚未运行。

## 图表

| 对照 | 图 |
|---|---|
| 同冻结状态的代理与实际 B32 | [common_state_proxy.pdf](figures/common_state_proxy.pdf) |
| 残差条件化与真实逐行更新 | [linearization_updates.pdf](figures/linearization_updates.pdf) |
| V3 同来源重训核稳定性 | [v3_gradient_kernel_stability.pdf](figures/v3_gradient_kernel_stability.pdf) |
| 条件差值误差与代理方差 | [physical_response_error_vs_proxy_sd.pdf](figures/physical_response_error_vs_proxy_sd.pdf) |
| 已测锚中的低方差选择 | [physical_low_variance_anchor_selection.png](figures/physical_low_variance_anchor_selection.png) |
| 已有匹配重训与真实逆序案例 | [actual_refit_cases.pdf](figures/actual_refit_cases.pdf) |
| 后验宽度和跨行预测 | [posterior_reassessment.pdf](figures/posterior_reassessment.pdf) |
| 历史收益和两个共同状态切换 | [historical_stage_and_branch.pdf](figures/historical_stage_and_branch.pdf) |
| 竞争假设证据与判别试验 | [competing_hypotheses_evidence.pdf](figures/competing_hypotheses_evidence.pdf) |

受控上样盲区新重训为零，现有匹配图来自已完成的 Task C，相关局部与全局效果也在 [旧真实重训对照图](figures/physical_local_vs_global_existing_fits.png) 单独报告。
