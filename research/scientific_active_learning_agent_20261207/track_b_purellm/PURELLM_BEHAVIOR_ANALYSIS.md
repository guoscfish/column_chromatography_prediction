# PureLLM 历史决策行为

原 A7/M2 的 180 个正式 B32 按 seed 和预算边界分组，使用逐轮实际选点、科学记忆及冻结后的拟合数据。匹配条件对根据实际记录判断。表中“引用”来自模型结构化提交，独立于后续重训表现。归档包含 24/180 轮已记录的外部内容介入，拟合使用 RTX 3090 和两类 A100。[180 轮数据](../../../studies/active_learning/numerical_al_v4_method_improvement_20261202/longitudinal/purellm_memory_feedback_repair.csv) · [外部介入审计](../../../reports/PURELLM_A7_EXTERNAL_INTERVENTION_AUDIT_20261130.md)

| 来源预算窗口 | B32 | 每批新增分子均值 | 每批与既有 L 的 EA 匹配对均值 | 每批与既有 L 的样品量匹配对均值 | 每批引用上一批观察的选择数均值 | 有结构化链接指向既有假设的批次 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L333–525 | 30 | 8.07 | 25.10 | 4.63 | 9.77 | 10/30 |
| L525–813 | 45 | 0.11 | 44.76 | 14.38 | 7.22 | 8/45 |
| L813–1005 | 30 | 0.00 | 57.37 | 19.90 | 5.83 | 0/30 |
| L1005–1485 | 75 | 0.00 | 61.43 | 22.55 | 4.33 | 1/75 |

历史决策随预算转向已有分子内的条件覆盖。已有分子支持扩大也自动增加匹配机会，表中计数无法单独识别模型主动转向的程度。L813 后 97/105 批至少有一个选择引用上一批真实观察，只有 1/105 批显式链接既有假设。L813 后 26/105 批有假设更新，18/105 批有状态变化。假设写入、文字解释及实际候选选择之间的关联必须逐项验证。[逐轮动作字段](../../../studies/active_learning/numerical_al_v4_method_improvement_20261202/longitudinal/purellm_memory_feedback_repair.csv)

以 seed 157 的正式历史 H-loadV2 为例，模型用此前 10/1 配对的 V2 +8.14 mL 提出 5/1 的迁移假设。5/1 的实测配对只增加 0.89 mL，原假设随后标记为 rejected 并归档。H-bromoEA 的位置异构迁移同样被真实选择后的结果否证。两案给出可核查的反馈更新。任何总体假设因果收益仍需比较同状态的替代 B32 并真实复拟。[假设版本](../../purellm_protocol_value_audit_20261205/protocol_hypothesis_versions.csv)

新版 Scientific PureLLM P0 的 Task D 原始收据包含 L333、L365、L397 三个五 seed 出发点的 480 个实际选择。三轮分别有 149、156、154 个选择提交了可验证的 O 证据，13、20、20 个选择写入了假设 ID，支持的严格单因素证据分别有 138、164、160 项。证据项可能属于同一个选择。P0 延续到 L653 的逐轮收据覆盖 55/55 个模型节点，包含单独保留的 2357 补跑。P1 主张检验“复核是否改变实际批次设计并提高学习收益”，评价按已执行 B32 和真实开发指标进行。[P0 选择及证据](../../llm_numerical_overnight_20261205/results/task_d/formal_L429_20261206/scientific_candidates.csv) · [P0 五 seed 轨迹](../../llm_numerical_revision_stagewise_20261206/results/a/five_seed_with_supplemental_2357/a_per_round.csv)
