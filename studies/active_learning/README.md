# 4g 主动学习与 LLM 选样

研究使用已完成点预测资格验证的 QGeoGNN-V2，关注 4g 分布内的标签效率、LLM 反馈与选样机制。[当前研究状态](../../docs/NEXT_STAGE_DECISION.md)汇总已完成比较与适用范围。

## 五种子研究

| 研究 | 完成情况 |
| --- | --- |
| [PureLLM 协议与 IVR 替换审计](../../research/purellm_protocol_value_audit_20261205/README.md) | 五个共同 seed 的 L333–493 配对曲线、实发协议核对及同状态替换结果。 |
| [NoCW 与 CW-gradient LCMD32](nocw_vs_cw_lcmd_five_to1485_20261112/README.md) | 两臂各五条轨迹完成至 L1485。[配对结果](nocw_vs_cw_lcmd_five_to1485_20261112/reports/paired_summary.json)和[验收记录](nocw_vs_cw_lcmd_five_to1485_20261112/reports/final_export_acceptance_20261116.json)已归档。 |
| [CW-visible Free32](../../reports/free_cw_final_20261112/README.md) | Sol 6.1 / xhigh 五条轨迹完成至 L1485，附逐种子配对曲线和原始回执。 |
| [EPIG v2 与 IVR](epig_prediction_oriented_v2_20261117/RESULTS.md) | 两臂各五条轨迹完成至 L1005。探索性验证中 EPIG 的全程平均 AULC 较低，原概率资格门槛仍未通过。 |
| [数值主动学习 V2](numerical_al_v2_20261127/RESULTS.md) | A100 同卡完成 Stage A、Stage B 及后续诊断。Gradient-IVR 通过 Stage A，未达到 Stage B 晋级门槛。 |
| [历史混合模型 Free32 与原梯度 LCMD32](../../reports/free_lcmd_five_seeds_to1485_20261026/REPORT.md) | 两臂各五条轨迹完成至 L1485，保留历史模型配置与授权记录。 |
| [连续 B32](qgeognn_v2_row_sequential_b32/FINAL_REPORT.md) | 在 L333–L1005，LCMD 和 Numerical Hybrid 的平均 AULC 相比 Random 均低约 23%，各五个种子占优。 |

## 历史对照与机制研究

封存报告中的命令以[当前复现入口](ARCHIVED_REPRODUCTION.md)为准。

| 研究 | 状态与解释 |
| --- | --- |
| [Free / LCMD 机制诊断](free_lcmd_mechanism_diagnostics_20261029/README.md) | 五种子完成轨迹的离线分析；不新增训练或 LLM 调用 |
| [Hybrid loading-cap 审计](hybrid_loading_cap_audit_20261029/README.md) | 阶段 A 离线诊断完成；阶段 B 因反证门槛暂停 |
| [LLM Scientist V2](qgeognn_v2_row_llm_scientist_v2/README.md) | 保留历史设计、冻结协议和执行记录 |
| [双专家核验记录](../../reports/dual_expert_two_seeds_to1005_20261021/verified_final_status.json) | seed157 完成 1005；seed6101 到 525 后因连接失败停止 |
| [CW 延长至 1005](qgeognn_v2_row_cw_selector_extension_to_1005/README.md) | 七臂×两个种子完成；Whitening 按要求停在 525；保留探索性解释 |
| [固定预算与自适应对照](qgeognn_v2_batch_adaptivity/FINAL_REPORT.md) | 相同 653 标签预算；自适应终点改善，学习曲线面积未改善 |
| [效率复核](qgeognn_v2_efficiency_review/REPORT.md) | 汇总终点、曲线面积、目标精度所需标签与计算成本，未重新训练 |
| [Kernel-IVR](qgeognn_v2_row_kernel_ivr_b32/FINAL_REPORT.md) | 完成探索性扩展，未建立优于 LCMD 的明确收益 |
| [IVR 机制审计](qgeognn_v2_ivr_mechanism_audit/FINAL_REPORT.md) | 在 Gate C 前停止，不支持新增效果验证的声明 |
| [小批量基准](qgeognn_v2_row_small_batch_benchmark/README.md) | B32/B16 对照；批大小效应仍需匹配总预算解释 |
| [Hybrid 扩展](qgeognn_v2_row_hybrid_extension/README.md) | 完成匹配的一步对照；说明、协议与结果已合并 |
| [LCMD 试点](qgeognn_v2_row_lcmd/FINAL_REPORT.md) | 大批量试点；后续完整连续曲线以上方研究为准 |
| [机制候选筛选](qgeognn_v2_row_innovation_screen/README.md) | 只比较固定几何与选样，不重训、不读取测试标签 |
| [CW 因子对照与反馈边界](qgeognn_v2_row_cw_selector_factorial/README.md) | 两种子开发实验，原门槛与后续方案分别解释 |
| [CW 延长至 653](qgeognn_v2_row_cw_selector_extension_to_653/README.md) | 开发后探索；六条轨迹各增加四轮，原 333–525 门槛不变 |

连续 B32 原始判定码 `NO_CLEAR_SEQUENTIAL_AL_GAIN` 对应 LCMD 与 Hybrid 之间的排名。比较方法时应使用相同划分、验证集和标签预算。

[早期 A1a 对照](4g/hybrid_batch_control/README.md)使用旧预测器与设计，单独作为历史记录。主动迁移随迁移研究归档，不列入 main 后续工作。

Free LLM 的[原设计](../../docs/research/4G_LLM_SCIENTIST_ACTIVE_LEARNING_V2_2026-09-26.md)、完整执行代码、冻结协议和历史记录继续保留在 main。

方法来由见[主动学习方法沿革](../../docs/research/主动学习方法沿革.md)和 [LLM 方案沿革](../../docs/research/LLM方案沿革.md)。报告复现命令见[脚本索引](../../scripts/README.md)。
