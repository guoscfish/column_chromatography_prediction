# 导师汇报第 6 页 · 五 seed 验证曲线至 L1485

![五 seed 验证学习曲线](page6_five_seed_to1485.png)

曲线使用同一组五个 seed（**157、887、2357、6101、12203**）的等权平均验证 NRMSE，每轮新增 32 个标签。Random（灰色）的五 seed 共同记录到 L1005，因此三种方法的共同窗口为 **L333–L1005**。图中 L1005 右侧的浅色区域展示 Free LLM 和 CW-LCMD 延续到 **L1485** 的观测均值。Random 的 L1485 指标留空。

| 图例名称 | 历史方法 | 逐 seed 输入 |
| --- | --- | --- |
| Random | `random`（历史 Random32） | [Random 归档曲线](../random_hybrid_to1485_20261122/validation_curves.csv) |
| Free LLM | `historical_free_mixed_model` | [历史 Free LLM 五 seed 曲线](../free_cw_final_20261112/validation_curves.csv) |
| CW-LCMD | `cw_gradient_lcmd32`（源文件中为 `cw`） | [CW-LCMD 五 seed 曲线](../../studies/active_learning/nocw_vs_cw_lcmd_five_to1485_20261112/reports/final_five_seed_L1485_20261116/validation_curves.csv) |

每个 seed 的三种方法在 L333 起点一致。Free LLM 和 CW-LCMD 的全窗曲线与[历史归档](../../studies/active_learning/llm_decision_behavior_audit_20261116/row_curves.csv)逐点一致，其中 seed 157、6101 的共同窗口与[上一版历史数据](../five_methods_cw_gradient_20261103/validation_curves.csv)一致。Random 的 110 条观测与[逐点审计](../../studies/reporting/advisor_ppt_20261118/sources/performance_curves.csv)一致至其保存精度，并指向同一批 fit audit。

折线连接保存的原始观测均值。没有新训练、平滑、插值或外推。均值 CSV 保留样本标准差（ddof = 1）。

## 验证指标

| 方法 | L1005 平均 NRMSE ↓ | 共同窗口 AULC ↓ | 共同窗口 nAULC ↓ | L1485 平均 NRMSE ↓ | L333–L1485 nAULC ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 0.513940 | 413.106696 | 0.614742 | — | — |
| Free LLM | 0.349855 | 341.914795 | 0.508802 | 0.334085 | 0.439159 |
| CW-LCMD | 0.354878 | 302.832636 | 0.450644 | 0.339061 | 0.406501 |

AULC 是相邻预算点间的梯形面积之和。nAULC 为 AULC 除以对应窗口预算跨度。PPT 中的 nAULC 列采用三种方法共有的 L333–L1005。

## 文件

- [PNG](page6_five_seed_to1485.png)、[PDF](page6_five_seed_to1485.pdf)、[SVG](page6_five_seed_to1485.svg)为同一张图。
- [逐 seed CSV](page6_five_seed_to1485_raw.csv)包含 480 条记录。[均值 CSV](page6_five_seed_to1485_means.csv)包含 96 条记录。[来源 SHA-256](source_hashes.json)记录输入快照和各方法的图中记录哈希。
- [PPT 副本](2026.11.22-Physical_RSI_修订版_第6页5-seed_L1485.pptx)基于下载目录中的 39 页修订版，沿用第 6 页图框和表格布局，更新图表、标题、结论和备注。
