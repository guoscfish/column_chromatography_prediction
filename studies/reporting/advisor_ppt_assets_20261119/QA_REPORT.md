# QA 报告

审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`。PNG 尺寸、单页 PDF、16:9 画幅及 SVG 矢量性已自动检查。各图的投影检查、数据一致性与边界见下表。已复用图沿用归档矢量路径，修改原文字可通过生成脚本重导。

| 页码与图件 | 格式检查 | 人工检查与源图核对 |
|---|---|---|
| P03 · `P03_al_loop_editable` | 3840×2160 · SVG 文字可编辑 · PDF 1 页 | 人工检查 H/L 与 U 各自输入、冻结顺序、按 ID 揭示移入 L、从同一初始化重拟合和回流箭头；NRMSE/AULC 区别与协议一致；画面无溢出。 |
| P06 · `F02_five_seed_auc_vs_endpoint` | 4000×2250 · SVG 文字为轮廓路径 · PDF 1 页 | 人工核对原 PNG 预览中左右读数、同 seed 灰线和空心均值符号，投影值是原始逐点复算后的 3 位小数。原 SVG 使用字体轮廓。 |
| P06 · `P06_combined_learning_curves` | 4000×2250 · SVG 文字可编辑 · PDF 1 页 | 人工查读 PDF 投影预览，五条曲线、离散度带和 Random32 终点可辨。核对 850 个原始点及每预算的固定五 seed。图上 Random32 五 seed 均值在 L1005 截止。 |
| P07 · `P07_m117_prediction_observation` | 3840×2160 · SVG 文字可编辑 · PDF 1 页 | 逐 ID 对齐 freeze、selection、feedback 及已发表病例；冻结 SHA 与 feedback 回执一致；r10/r11 checkpoint 不同；对照旧图右侧，端点三位小数吻合并以原精度差分；文字和线型清晰。 |
| P08 · `P08_free_decision_failure` | 3840×2160 · SVG 文字可编辑 · PDF 1 页 | 逐批复算 793/3360 和 186/3360；历史 L 匹配另列数据；证据计数与科学审计相符；对照 F05 与源验证，全部 127 批有首错，440/3634，清楚区分分母并注明人工例外。 |
| P10 · `P10_representation_pipeline` | 3840×2160 · SVG 文字可编辑 · PDF 1 页 | 人工核对中心、跨度符号、冻结尺度与 q50 输出索引；核对两输出全网雅可比压为 512 维；流程箭头和文本可读。 |
| P11 · `P11_acquisition_comparison` | 3840×2160 · SVG 文字可编辑 · PDF 1 页 | 对照本地目标定义及 Bickford Smith et al., AISTATS 2023（https://proceedings.mlr.press/v206/bickfordsmith23a.html）；五个图例均为示意；无性能坐标或臆造统计量。 |
| P12 · `P12_combined_numeric_panels` | 4000×2250 · SVG 文字可编辑 · PDF 1 页 | 人工查看 PNG 及 PDF 独立渲染，确认双面板各有轴标签、粗细线可辨、逐点非单调和四对二方法读数表无重叠。核对左 440、右 220 个原始档点，SVG 含 53 个文本节点。PDF 单页，PNG 4000×2250。 |
| P13 · `P13_same_state_winner_heatmap` | 4000×2250 · SVG 文字可编辑 · PDF 1 页 | 人工查看 PNG 和 PDF，8 行按种子/预算/来源可读，前三组各 8×3、每组每行仅一项红色胜者。72 数字和 24 个胜者来自主汇总，变更标记逐行与归档 winner_matrix 一致；SVG 125 个文本节点。PDF 单页，PNG 4000×2250。 |
| P15 · `P15_F03_hybrid16_lcmd16_two_seed` | 4000×2250 · SVG 文字为轮廓路径 · PDF 1 页 | 通过人工读图、PNG/SVG/PDF 格式与原封存 SHA 校对。两个 seed 独立面板、真实回升和阶段比分可读；L813 虚线与脚注明确。保留早期反例及配置变更说明。 SVG 文字为矢量外框；字体或布局可由脚本重导。 |
| P16 · `P16_F04_hybrid_replay_71_batches` | 4000×2250 · SVG 文字为轮廓路径 · PDF 1 页 | 通过人工读图、PNG/SVG/PDF 格式与原封存 SHA 校对。人工确认两面板百分比单位、个别状态小点与 seed 均值菱形可区分，图左显示 262/576 和 293/560，右覆盖小数按图标四舍五入。 SVG 文字为矢量外框；字体或布局可由脚本重导。 |
| P17 · `P17_qgeognn_loading_volume_sensitivity` | 4000×2250 · SVG 文字为轮廓路径 · PDF 1 页 | 通过人工读图、PNG/SVG/PDF 格式与原封存 SHA 校对。左右对数/线性轴标清楚且都用 mL。补充小表与 F06 区分，建议右上另列 165 对的两端点数值。 SVG 文字为矢量外框；字体或布局可由脚本重导。 |
| P18 · `P18_qgeognn_condition_path` | 3840×2160 · SVG 文字可编辑 · PDF 1 页 | 逐字段核对 edge_attr 与 typed_inputs；核对源码 pooled + residual、Linear(128,6)→ReLU、推理截断和输出顺序；两个通路和同一预测头清楚。 |
| P19 · `P19_qgeognn_15fit_negative_control` | 4000×2250 · SVG 文字为轮廓路径 · PDF 1 页 | 通过人工读图、PNG/SVG/PDF 格式与原封存 SHA 校对。配对线、平均菱形、两种单位及预设门槛均可读。上片备注应给实际训练行数及两 seed 各 1 行原验证条件重合。 SVG 文字为矢量外框；字体或布局可由脚本重导。 |
| P20 · `P20_literature_mechanism_map` | 3840×2160 · SVG 文字可编辑 · PDF 1 页 | 人工查读 PDF 预览，三行机制、两类原任务和 Row 目标均可辨；与论文版次及图源清单复核。 |
| P26 · `P26_research_routes_map` | 3840×2160 · SVG 文字可编辑 · PDF 1 页 | 人工查读 PDF 预览，检查 A–D、投影正文与笔记 1–13 顺序及映射。 |
| P27 · `P27_critic_loop` | 3840×2160 · SVG 文字可编辑 · PDF 1 页 | 人工核查 PDF 提案分流、定向修订、冻结重训与对照四臂，验证计划乘法。 |
| P28 · `P28_hypothesis_feedback_loop` | 3840×2160 · SVG 文字可编辑 · PDF 1 页 | 人工查读 PDF 中已观察案例和 Proposed 节点，核对 P07 全精度差的方向、单位和三位小数。 |
| P30 · `P30_F09_selected_quantile_interval_coverage` | 4000×2250 · SVG 文字为轮廓路径 · PDF 1 页 | 通过人工读图、PNG/SVG/PDF 格式与原封存 SHA 校对。横轴阶段及名义 80% 参考线明确，区间为 seed 最小–最大。正文可另标整体覆盖两个精确百分比。 SVG 文字为矢量外框；字体或布局可由脚本重导。 |
| P31 · `P31_qualification_roadmap` | 3840×2160 · SVG 文字可编辑 · PDF 1 页 | 人工查读 PDF，确认阶段顺序、拟议预算、门槛与并行 D 均可辨。 |

ZIP 解压校验逐项核对图件 SHA-256，相关审计表和可编辑文件与图件一同交付。
在独立解压目录用随包读数重绘 14 张新图，PNG 与交付版逐字节相同。六张历史图也从包内读数和旧绘图模块重导出三种格式，重导的 SVG 均含文本节点。
