# 已有实验的机制诊断

分析使用已封存的 Task B/C/D，新增 API、模型拟合和梯度 bank 均为 0。逐样本分析核对了固定开发集顺序、预测文件哈希和两端点 RMSE。选点分析核对了批次冻结、揭示回执和下一轮有序 L/U。标签读取限于开发集以及 Task B 切换臂已经冻结并揭示的两个 B32，测试标签访问为 0。

## Task B：seed 157 的 L557→589

切换臂 NRMSE 从 0.505566 降为 0.431842，改善 **0.073724**（14.58%）。这个 seed 占同轮五 seed NRMSE 降幅总和的 **63.62%**。前一轮 L525→557 的 NRMSE 从 0.504742 升至 0.505566。这个序列来自历史协议的 L525 起点。 [L813 逐轮指标](../llm_numerical_overnight_20261205/results/task_b/L813/per_round.csv)

| 预算 | L / U 行数 | V1 RMSE，mL | V2 RMSE，mL |
| --- | ---: | ---: | ---: |
| L525 | 525 / 2805 | 3.5564 | 6.0363 |
| L557 | 557 / 2773 | 3.6359 | 5.8639 |
| L589 | 589 / 2741 | 3.1817 | 4.8094 |

原始平方误差总和下降 1288.03 mL²（V1）和 4682.10 mL²（V2）。采用固定 L333 尺度并对两个端点等权后，V1 和 V2 分别贡献 **53.0%**、**47.0%** 的净归一化平方误差下降。严格 PE/EA 差值 MAE 在 118 对开发条件上从 2.536 / 5.379 mL 降至 2.066 / 3.849 mL，严格上样量的 36 对近乎持平。 [开发集逐样本平方误差](mechanism/task_b_157_development_sse.csv) · [严格条件响应](../llm_numerical_overnight_20261205/results/task_b/L813/condition_response.csv)

- 两轮各有 32 个当时 L 中未出现的模型输入组合，L 中均为 216 个分子。第一批涉及 29 个分子和 9 种 Bemis–Murcko 骨架，第二批为 30 和 11。第一批有 17 行 PE/EA 50/1、28 行 DCM 上样，第二批为 8 和 23。EA 体积分数中位数从 1.96% 到 9.09%，上样量中位数均为 149.25 mg，上样溶剂为 300 µL 的行数为 19 和 20。按骨架、EA 分段、上样量分段、溶剂和体积联合分组，两批各引入 14 个当时 L 中空缺的分组。 [两个实际批次与已揭示标签](mechanism/task_b_157_selected_rows.csv) · [L/U 联合分布](mechanism/task_b_157_joint_input_counts.csv)
- 416 个开发行中，229 行误差下降，187 行上升。下降最多的 5 行占所有下降行贡献总和的 **57.9%**，前 10 行占 **68.8%**。按 L557 误差排序的最高十分位（42 行）贡献全部净下降的 **94.1%**。PE/EA 50/1 的 52 行贡献 **71.2%**，PE/EA 10/1 的 60 行净恶化。DCM 上样的 297 行贡献净下降的 **95.9%**，单苯环骨架的 257 行贡献 **73.7%**。这些条件分组彼此重叠。 [分组明细](mechanism/task_b_157_development_groups.csv)
- 贡献最大的三个开发行分别为 acetophenone oxime、methyl 4-iodobenzoate 和 2-acetylfluorene。第二批均有同分子且同上样溶剂的实际实验。前两个分子的新增行与对应开发行共享 PE/EA 50/1 和上样溶剂体积，新增行的上样量分别为 100 和 101 mg，对应开发行为 150 和 202 mg。第三个分子有两条新增行，分别与该开发行共享上样量或 PE/EA。这些是同分子条件邻近的观察证据，单点贡献仍需匹配重训识别。 [已选实验](mechanism/task_b_157_selected_rows.csv) · [开发集逐样本平方误差](mechanism/task_b_157_development_sse.csv)

## Task D：seed 6101 的原始 L333 配对

| 路径 | L365 NRMSE | 真实收益 L333−L365 | V1 / V2 RMSE，mL | PE/EA 差值 MAE，mL |
| --- | ---: | ---: | ---: | ---: |
| 共同 L333 | 1.012300 | — | 5.8105 / 11.7526 | 2.3227 / 4.6495 |
| A 原 IVR | 1.031036 | −0.018736 | 6.0602 / 11.6059 | 2.0047 / 4.6750 |
| B 原 PureLLM | 0.739880 | +0.272420 | 4.1579 / 8.8065 | 2.2959 / 4.3813 |
| C Numerical-first | 0.941459 | +0.070841 | 5.4994 / 10.6871 | 1.9556 / 4.2017 |

严格 PE/EA 差值指标基于 107 对开发条件。C 在局部响应指标的两端点均低于 B，B 的整体点预测误差最低。 [正式逐轮结果](../llm_numerical_overnight_20261205/results/task_d/formal_L429_20261206/per_round.csv) · [严格条件响应](../llm_numerical_overnight_20261205/results/task_d/formal_L429_20261206/condition_response.csv)

- A 与 B 只共享 C-1333。C 保留 A 的 24 行及 B 的 9 行。程序先处理带已验证单因素证据的候选，将 5 个其他类型的科学候选排到这类候选之后。8 个替换额度在程序审查序位 12（LLM 原位次 13）的 C-1515 用完。余下 20 行记为 swap_cap，另有 3 行因为所依赖的候选缺席而无法插入。零行被完整 gain 门槛直接拒绝，最终完整 gain 从 7.940899 变为 7.836861（−1.31%）。排序、依赖和名额共同塑造了实际批次，单独调整排序的反事实尚无重训结果。 [实际批次交并集](mechanism/task_d_6101_batch_membership.csv) · [32 条接受和拒绝回执](mechanism/task_d_6101_fusion_dispositions.csv)
- 原科学审查关注弱洗脱条件下两端点可分离的响应、稠合碱性杂环的非单调预测、强洗脱的异常起始点，以及模型无法区分的流速对照。两组互补实验也有明确记录。C-1515/C-0002 用同一已测锚分别改变洗脱比例和 DCM 上样体积，C 只保留 C-1515。C-1038/C-0847 分别考察 lutidine 的比例外推与上样量响应，两行都因替换名额用尽而缺席。两组各自以已测锚支持，程序日志中的必要候选边未编码这些联合目的。 [原联合审查](mechanism/case_summary.json) · [逐点决策](mechanism/task_d_6101_fusion_dispositions.csv)
- 结构化依赖共记录 7 条指向待测 C 的严格对照。全部对照未进入 B 的实际 B32，属于待测对照关系。C 中也没有一条边的两端同时保留。3 条触发拒绝的关系为 quinoline C-2037 → C-0660、ethyl acetoacetate C-1247 → C-1371、2-acetonaphthone C-2542 → C-2329。C-1909 的对照 C-2123 在 C 中，C-1909 本身因名额未入选。 [逐点依赖和最终槽位](mechanism/task_d_6101_fusion_dispositions.csv)
- 对比 C，B 的净归一化平方误差下降为 140.99，PE/EA 5/1 及 10/1 分别贡献 83.36、50.04，合计 **94.6%**，50/1 净恶化 3.26。萘骨架 21 行贡献 70.34，其中 OCCc1cccc2ccccc12 的两行合计 62.68。416 行中 212 行改善，204 行恶化。缺失的批次互补性与开发误差分布均有记录，当前无实验把特定候选或对照与这些区域的改善单独绑定。 [逐样本对照](mechanism/task_d_6101_development_sse.csv) · [条件区域与分子族分组](mechanism/task_d_6101_development_groups.csv)

## 同起点的 IVR 代理值与真实学习收益

每组只比较同一个 seed、同一个冻结起点的三个完整 B32。真实收益为拟合前 NRMSE 减去拟合后 NRMSE。IVR gain 判为近似相等使用 rtol=1e-8 和 atol=1e-10。每个种子有三对排序，统计为描述性计数。 [逐组真实收益和代理值](mechanism/same_state_gains.csv) · [每对排序](mechanism/same_state_pair_ranks.csv)

| 历史比较 | 共同窗口 | 同向 / 反向 / 代理值并列 | 完整排序同向 seed |
| --- | --- | ---: | ---: |
| Task D · IVR、PureLLM、Numerical-first | L333→365 | 5 / 10 / 0 | 0 / 5 |
| Task C · IVR 与两种单点修订 | L333→365 | 4 / 8 / 3 | 0 / 5，一组有并列且其余两对同向 |
| Task B · 切换 IVR、历史继续、切换 Random | L525→557 | 8 / 7 / 0 | 1 / 5 |

Task D 的 6101 在同一状态下，gain 依次为 A 7.940899、C 7.836861、B 6.029945，真实重训的排序完全相反。Task B 同起点的 157 也完全反向，且这个 seed 的大幅改善发生在下一轮。Task B 的自有 IVR 路径和 Task D L365 后的各臂持有不同状态，横跨这些状态的代理值比较缺少共同起点。L333 与 L525 的同向率来自不同候选策略和实验背景，当前无法从中估计关系随阶段变化的方向。 [Task B 共同状态 gain](../llm_numerical_overnight_20261205/results/task_b/L813/shared_L525_proxy.csv)

## 复现

在仓库根目录用已有 NumPy、pandas 和 RDKit 环境运行。GPFS 输入目录为已有研究根，脚本只打开上述两组轨迹的拟合、选点和揭示回执、L/U 和开发数组，以及 6101 已验收的科学提议与执行回执。 [分析入口](mechanism.py) · [数值摘要](mechanism/case_summary.json)

```bash
python -m research.llm_numerical_revision_stagewise_20261206.mechanism \
  --artifacts-root /1/column_chromatography_prediction/llm_numerical_overnight_20261205
```

输出表按开发行记录 q50 平方误差及其变化。组内归一化平方误差为行级 `0.5 × [(V1误差/V1尺度)² + (V2误差/V2尺度)²]` 之和。不同条件轴可以覆盖同样的开发行，各轴分别计算。
