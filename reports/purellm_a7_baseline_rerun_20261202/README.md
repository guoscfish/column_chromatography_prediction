# PureLLM A7 重跑结果

12 月 2 日的 Astra/xhigh 重跑从 L333 开始。五个种子各完成五次 B32 选样和重训，均达到 L493。共收到 26 条模型回复，其中一条触发修正。L493 的五种子平均验证集 combined nRMSE 为 0.652499。此前的 Sol/max 试跑共发出七次请求，五个种子均停在 L333。[逐预算比较](astra_xhigh_l493/stage1_comparison.json) · [请求、回复与计量归档](SPOOL_ARCHIVE.md)

## 计算平台文件

| 运行 | 科学文件 | 下载 | SHA-256 清单 |
|---|---:|---|---|
| Astra/xhigh | 508 | [逐轮归档](platform/astra_xhigh_l493.tar.gz) | [平台与归档散列](platform/astra_xhigh_l493_sha256.csv) |
| Sol/max | 49 | [起点与尝试记录](platform/sol_max_l493.tar.gz) | [平台与归档散列](platform/sol_max_l493_sha256.csv) |

归档保留各 seed 的初始状态、验证指标和预测。Astra 的逐轮文件还含选样、冻结批次、反馈、模型记忆、训练曲线、拟合审计和状态转移。已将五个种子共 25 次转移的预测、验证指标、拟合回执、模型记忆、选样冻结和反馈散列逐项与平台记录核对。

清单的 `platform_sha256` 对应 GPFS 源文件，`archive_sha256` 对应解包后的文件。运行合同和轮次绑定文件移除了服务接入地址，其余导出文件保留平台原字节。模型权重与可再生成的图缓存保存在计算平台。原始运行目录位于 `/1/column_chromatography_prediction/purellm_a7/runs/` 下的 `a7-baseline-tremend-gpt62-astra-xhigh-l493` 和 `a7-baseline-gpt62-sol-max-l493`。
