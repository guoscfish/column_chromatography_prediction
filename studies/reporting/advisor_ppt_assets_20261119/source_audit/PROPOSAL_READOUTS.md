# 文献与拟议机制图的编辑读数

| 页 | 图上组织 | 判定或编辑口径 |
|---|---|---|
| P20 | 可信语言知识（HILO、LLINBO、LGBO）；动态采集（LMABO）；概率表示与科学模型（GOLLuM、BMD） | HILO/LLINBO/LGBO/LMABO/GOLLuM 关联 BO 目标。BMD 关联显式模型发现。本项目用新标签重训看预测误差。每个文献入口见 [裁剪清单](../paper_requests/WORK_PAPER_CROPS.md)。 |
| P26 | A 决策层、B 科学反馈、C 动态分配、D 模型层 | A 近期验证，B 潜在研究主线，C 根据结果推进，D 并行基础。13 条映射为 1C、2A、3D、4A、5B、6D、7D、8A/B、9A/C、10C、11C/跨任务、12A/B、13A/C。 |
| P27 | Proposal → Verifier 与 Critic → 局部修订 → 冻结/揭示/重训 | 5 seed × 2 个选前状态 L525/L1005 × 4 臂 = 40 个计划 fits。四臂为原 Free、Critic+局部修订、等预算无几何诊断的 Placebo 重答、raw Gradient-LCMD32。主比较 Critic 对 Free 及 Placebo 两个差。 |
| P28 | 可证伪假设 → 绑定已观察 H → 数值诊断 → 区分性采集 → 反馈与修订 | m117 是已观察示例，选前/选后时间分离，实值见 [P07 读数](P07_m117_prediction_observation_plot_data.csv)。局部非单调、区域性模型失配、观测噪声或遗漏变量为待检验解释。2×2 指显式化学包 × 历史反馈。 |
| P31 | 阶段 0 可靠性 → 1 Critic → 2 信息消融 → 3 短序列和多 seed；并行 D | 40 和 20 为计划 fits。阶段 1 要控制重答预算，阶段 2 需要预测增量，阶段 3 按预定窗口、种子与成本验证 raw AULC。并行 D 要联合判断局部差分及开发验证整体 NRMSE。 |

可用 `scripts/plot_research_mechanisms.py` 编辑文本、重导 PNG/SVG/PDF。SVG 保留文本节点。作者端使用 Matplotlib 的 DejaVu Sans 和 macOS Heiti SC Medium，跨系统可安装 Noto Sans CJK SC 或使用已有同类投影字体并检查换行。
