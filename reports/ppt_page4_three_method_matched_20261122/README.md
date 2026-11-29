# PPT 第 4 页 · 三方法主动学习对比

本图使用 4g row-level 主线的五个 seed（157、887、2357、6101、12203），每轮新增 32 个标签。每条曲线包含 L333–L1005 的 22 个实测预算点。Random 的五 seed 共同完成预算为 L1005，CW-LCMD 和 Free LLM 已完成至 L1485。第 4 页统一截断到三方法共有的 L333–L1005，以便在相同预算下比较。

## 来源与审核

| 图例 | 输出 ID | 源文件 | 来源方法 |
| --- | --- | --- | --- |
| CW-LCMD | `cw_lcmd` | [CW-LCMD 发布曲线](../../studies/active_learning/nocw_vs_cw_lcmd_five_to1485_20261112/reports/final_five_seed_L1485_20261116/validation_curves.csv) | `cw` |
| Free LLM | `free_llm` | [Free LLM 发布曲线](../../reports/free_cw_final_20261112/final_curves_20261112/validation_curves.csv) | `new_free_cw_sol61_xhigh` |
| Random | `random` | [Random 五 seed 验证曲线](../../reports/random_hybrid_to1485_20261122/validation_curves.csv) | `random` |

Free LLM 的图例与 CSV 展示名统一为 **Free LLM**。逐 seed CSV 的 `source_method_name` 保留原始方法 ID，便于追溯。

Random 选择五 seed 汇总中的原始主线 sequential B32 记录。该文件覆盖所需的 110 个点，保留原存储精度，并为每个点提供 fit audit 的原始路径和 SHA-256。对照 [综合诊断逐轮表](../../studies/active_learning/comprehensive_history_diagnostics_20261112/tables/round_metrics.csv) 与 [导师汇报存档](../../studies/reporting/advisor_ppt_20261118/sources/performance_curves.csv) 的同窗 110 点，三份来源指向相同 fit audit，数值在存档舍入精度内一致。

对三方法的 330 个点逐条验证了 fit audit 与 checkpoint 哈希、验证样本、初始化、训练配置、4g split 和固定的 L0 NRMSE 分母。每个 seed 的三方法 L333 起点一致。按第 4 页的汇报范围移除了 `gradient_lcmd`。本页聚焦 CW-LCMD 的数值选样效率、Free LLM 的整窗表现及 Random 基线。

## 图形与数值

纵轴为 validation NRMSE，越低越好。曲线为五 seed 算术均值，折线连接相邻观测点。未做平滑、插值或外推。图中只展示均值。均值 CSV 同时保留样本标准差（ddof=1）和 SEM（sample SD / √5）。

| 方法 | L1005 平均验证 NRMSE |
| --- | ---: |
| CW-LCMD | 0.354878 |
| Free LLM | 0.378752 |
| Random | 0.513940 |

[PNG](page4_three_method_matched.png)（3840 × 2160）、[PDF](page4_three_method_matched.pdf) 和 [SVG](page4_three_method_matched.svg) 为同一张 16:9 图。[逐 seed 数据](page4_three_method_raw.csv)有 330 行，[均值](page4_three_method_means.csv)有 66 行。[来源哈希](source_hashes.json)记录导出时读到的文件字节和固定窗口的记录哈希。源汇总随续跑进度更新时，可用固定窗口哈希核对本页使用的记录。
