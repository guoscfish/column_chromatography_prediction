# 待确认同步到主稿的勘误

01 和 03 原文件保留。下面的修正已纳入本包对应图件或图源说明。

| 位置 | 主稿原口径 | 建议同步 | 核验依据 |
|---|---|---|---|
| P07、P28 | m117 示例中 V1 变化 −3.238 / +2.491 mL | 采用源值先作差再舍入，预测 **−3.239 mL**，实测 **+2.492 mL**。四个端点的展示值保持原精度。 | [P07 全精度读数](source_audit/P07_m117_prediction_observation_plot_data.csv) |
| P08 | 23.60% 对 5.54% 为“严格单因素历史对照名额” | 两个数对应**批内**严格单因素对照名额，New CW-Free 793/3360、Random32 186/3360。若讲跨批配对至已有 H，另用 2395/3360（71.28%）和 2427/3360（72.23%）。 | [P08 分母与行为字段](source_audit/P08_free_decision_failure_plot_data.csv) |
| P08 | 127/540 已接受批次 | 保留 127/540 作为历史接受批次口径，并可注明分母含一次有记录的人工 ID 修正。严格原答回执口径为 127/539。 | [纠错复核](source_audit/replay_numeric_audit.md) |
| P12 | 历史数值结果和 GP 结果的共图资格待核 | 共用初始状态、预测尺度和下游训练协议已核证。图保留两个研究面板。补充 Kernel-IVR 时选定指标层，五 seed 验证为 0.472446/0.373631，原报告的 0.500070/0.395913 为冻结后测试汇总。 | [P12 资格审计](source_audit/NUMERIC_LEARNING_AUDIT.md) |
| P13、P23 | 第一批与第二批赢家变化 5/8 | 明确为 **+32 与 +64 的端点 NRMSE 赢家**，另列两批 short-AULC 的 4/4/0。 | [P13 三列 winner](plots/P13_same_state_winner_heatmap_plot_data.csv) |
| P21 | LLINBO Fig. 1 三机制 | 明确使用 **2025 v1 Fig. 1**。2026 v3 Fig. 1 为 Constrained 单步示例。 | [arXiv v1](https://arxiv.org/pdf/2505.14756v1) · [arXiv v3](https://arxiv.org/pdf/2505.14756v3) |

SelectLLM 流程可锁定 v7 Fig. 3。LMABO 和 BMD 的所列数值均核对通过，正式图旁写清归一化口径。各论文版本和原图定位见 [Work 裁剪清单](paper_requests/WORK_PAPER_CROPS.md)。
