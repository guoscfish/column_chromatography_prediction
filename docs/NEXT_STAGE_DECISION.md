# 当前研究状态

更新于 2026-11-23。项目使用 QGeoGNN-V2 研究 4g 数据上的标签效率、LLM 反馈与选样机制。各研究的样本、预算和判定规则以对应协议与最终结果为准。

## 已完成的五种子比较

| 研究 | 验证结果 | 证据 |
| --- | --- | --- |
| NoCW LLM32 与 CW-gradient LCMD32，L333–L1485 | 10 条轨迹及 360 次后续拟合通过验收。CW-gradient LCMD 的平均归一化 AULC 为 0.40650，NoCW 为 0.44581。五个种子的 AULC 均偏向 CW-gradient LCMD，L1485 端点有四个种子偏向它。 | [配对结果](../studies/active_learning/nocw_vs_cw_lcmd_five_to1485_20261112/reports/paired_summary.json)、[验收记录](../studies/active_learning/nocw_vs_cw_lcmd_five_to1485_20261112/reports/final_export_acceptance_20261116.json) |
| CW-visible Free32，L333–L1485 | 五条 Sol 6.1 / xhigh 轨迹完成 180 批。与历史混合模型 Free32 相比，其平均 L1485 NRMSE 较低（0.32270 对 0.33409），平均归一化 AULC 较高（0.45419 对 0.43916）。两次运行的版本与执行差异限制了对 CW 的因果解释。 | [最终报告](../reports/free_cw_final_20261112/README.md) |
| EPIG v2 与 IVR，L333–L1005 | 五对轨迹完成 210 次后续拟合。EPIG 平均 AULC 低 2.54%，五个种子均占优；L1005 端点只有两个种子占优。该结果来自探索性配对验证，原概率资格门槛仍未通过。 | [学习结果](../studies/active_learning/epig_prediction_oriented_v2_20261117/RESULTS.md)、[研究说明](../studies/active_learning/epig_prediction_oriented_v2_20261117/README.md) |

Random32 与 Numerical Hybrid32 的五种子续跑目标是 L1485。截至 2026-11-23，两种方法已完成的五种子共同预算为 L1005，续跑仍在进行。

## 预测器

**QGeoGNN-V2 已完成 4g 点预测资格验证**。

- 458,952 个参数均有梯度；与 R2-pruned 在 4,163 行上的六输出完全相同。
- 三个固定种子的 row / compound 六次验证完成。Row 插值和新 target-compound 泛化是不同任务。
- Clean 是 `FAILED_POINT_PERFORMANCE_ARCHITECTURE_EXPERIMENT`，仅作历史负结果。
- 当前分位数头可用于点预测，覆盖率和分位数交叉审计仍限制其不确定性解释。
- 三个全量训练模型对上样体积的预测响应仍不稳定。相关分析区分了训练与验证上的条件对，并披露了标签边界事故和隔离处理。[体积响应审计](../studies/predictor/full_training_volume_response_audit_20261117/FINAL_DECISION.md)

证据：[工程验证](../studies/predictor/final_v2_engineering/README.md)、[4g 正式报告](../studies/predictor/final_4g_qualification/FINAL_4G_QUALIFICATION_REPORT.md)、[分位数审计](../studies/predictor/final_4g_qualification/README.md#记录-3)。

## 历史对照与机制研究

| 已完成工作 | 结论 |
| --- | --- |
| LCMD one-step pilot | 大批量一次选点有正信号；不等于完整曲线或 compound 鲁棒性 |
| B32 / B16 benchmark、Hybrid extension | B32 LCMD 有正信号；不同新增预算不能单独识别 batch-size effect |
| Sequential B32，333→1005 标签 | LCMD / Hybrid 平均 AULC 比 Random 低约 23%，均 5/5 种子获胜 |
| Kernel-IVR extension | `NO_CLEAR_IVR_IMPROVEMENT`；AULC 比 LCMD 差约 4.28%，仅 1/5 获胜 |
| IVR mechanism audit | `STOP_BEFORE_GATE_C`；稳定性门槛未过，没有新增训练或效果验证 |
| Phase 0 efficiency review | 重新整理端点、AULC、N80/N90/N95 与计算成本，没有重新训练 |
| [历史 Free32 与原梯度 LCMD32](../reports/free_lcmd_five_seeds_to1485_20261026/REPORT.md) | 两臂各五个种子至 L1485。历史 Free32 含混合模型前缀，原梯度 LCMD32 与上述 CW-gradient LCMD32 使用不同选样几何。 |
| [固定预算 Static / Adaptive](../studies/active_learning/qgeognn_v2_batch_adaptivity/FINAL_REPORT.md) | 两臂均至 L653。Adaptive 验证端点改善，全程 AULC 未改善。 |
| [双专家复核](../reports/dual_expert_two_seeds_to1005_20261021/verified_final_status.json) | Seed 157 到 L1005，seed 6101 在 L525 后遇到连接故障停止。 |
| [CW 两种子扩展](../studies/active_learning/qgeognn_v2_row_cw_selector_extension_to_1005/RESULTS.md) | 七臂各两个种子完成至 L1005，Whitening 两条轨迹按原约定停于 L525。 |

Sequential B32 的判定码 `NO_CLEAR_SEQUENTIAL_AL_GAIN` 对应 LCMD 与 Hybrid 之间的排名；两者在该协议中相对 Random 均有学习曲线面积改善。其他证据见[主动学习索引](../studies/active_learning/README.md)。

## 迁移学习已归档

自 2026-10-28 起，迁移学习保存在 `codex/archive-transfer-20261028` 并停止维护，main 不再安排迁移或主动迁移的后续实验。原有结果、限制与判断见归档分支的迁移索引；[阅读和复现方式](README.md#迁移学习归档)及[分离清单](repository/RESEARCH_SCOPE.json)保留恢复信息。

## 解释边界

- Row、target-compound holdout、source-unseen OOD 不能互换；target-compound holdout 不等于源模型没见过该分子。
- 低标签无阈值、过滤后 FULL-data、旧论文复现的总体与尺度不同，不能混合排名。
- 复用已暴露测试集的结果是开发性证据。不得按测试结果改冻结规则或追加候选。
- 终点 NRMSE 与相同预算窗口内的 AULC 分别报告。已归档研究中的计划与运行进度按各自日期理解。
