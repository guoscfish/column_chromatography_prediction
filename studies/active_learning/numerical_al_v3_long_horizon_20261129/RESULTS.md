# 连续 V3 结果

六种方法、五个种子的 30 条轨迹均已封存至 L1485。Gradient-IVR32 的 L1485 五种子平均开发集 NRMSE 为 0.3303，Hybrid K3 为 0.3433，Random32 为 0.4458。[最终报告](reports/sealed_L1485/RESULTS.md) · [完整学习曲线](reports/sealed_L1485/curves.png) · [逐轮数据](reports/sealed_L1485/per_round.csv)

历史 A100 Stage A 的 25 条目标轨迹均已找到并匹配 L429 权重摘要。V3 的连续训练进度见[运行记录](PROGRESS.md)。同卡 Stage B 来自历史 Random L813 分叉，未拼入 V3 的各方法曲线。

当前可按 [L333 同状态离线资格](FIXED_CHEMICAL_DIAGNOSTICS.md) 解读机制覆盖。学习曲线、分阶段 AULC 和阈值采用实际逐轮开发验证分数。L813 或 L1005 窗口有完整真实分数后才计算；不会使用 running minimum 替代。
