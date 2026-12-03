# 运行进度

本研究的起始基线为 `62aec75b1b37f0abf0b8c0e2ade9fd7b47552713`。V4 工作在独立研究目录与独立 GPFS 根。报告时区为 Asia/Shanghai。

| 工作项 | 最新已核验状态 |
|---|---|
| 数学与回归 | 162 条 V4、V2、V3 与 block-IVR 测试通过。 |
| 冻结重放 | 50/50 历史 Gradient-IVR / Core-set 状态与 180/180 Fixed Chemical 批次有序精确复现。最终 FL 实现 50/50 个状态的 Current-U 与 U0 B32 对齐。 |
| GPU 资格 | 当前物理 A100 在五个 Random L685 复拟上全部通过，tensor-state 全部一致。 |
| PureLLM | 5 个 L1485 轨迹，185 个 checkpoint，180 个接受批次。7 种方法共 1,260 个统一行为记录，五批 Phase D 输入已封存。 |
| Phase A | L333–525 的 20 条轨迹完成 120/120 次新拟合。北京时间 12 月 3 日 01:37 封存。 |
| Phase B | L813–909 的 25 条轨迹完成 75/75 次新拟合，05:12 封存。 |
| Phase D | 五条 PureLLM 真实首批重放完成 5/5 次新拟合，05:20 封存。 |
| Phase C、E | 封存复核记录两阶段均为 Hold。 |

GPFS 根为 `/1/column_chromatography_prediction/numerical_al_v4_method_improvement_20261202`。三个阶段的回执均为 COMPLETE，失败计数为零，物理卡为 `GPU-96f867df-160e-9c31-0c4c-de29195f6d70`。[阶段 A](receipts/completed_v4/phase_A/complete.json) · [阶段 B](receipts/completed_v4/phase_B/complete.json) · [阶段 D](receipts/completed_v4/phase_D/complete.json)

首次硬件预检读取到不同散列的旧 release，首次 Stage A 离线重放也遇到两种 L/U 哈希口径。两项均在 V4 中改为与归档精确绑定的入口后恢复。资格回执与重放结果由后续独立成功作业产生。作业错误和重试日志存于各自 GPFS 运行目录。[配置](FROZEN_CONFIG.json) · [本地运行快照](receipts/phase_A_status.json)

## 2026-12-03 归档核对

晚间从 GPFS 取得的完成快照包含 50 份起点回执、250 份拟合回执、200 对选择和揭示回执、420 个导出的 latent 和 L/U 数组，以及各阶段的合同、状态和完成回执。逐轮表的 250 个拟合散列与回执一致，全部 200 个 B32 的有序 ID 与选择回执一致。Phase D 的五个 B32 与事前封存输入逐一相符。[运行证据](receipts/completed_v4/) · [预封存首批](PURELLM_PHASE_D_BATCHES.json) · [最终复核](supplement/phase_review.json)

首版交付和早期进度保存在 [初版交付回执](DELIVERY_RECEIPT.json)、[早期计算台账](receipts/compute_snapshot_20261202T2059_CST.json) 和 [早期补充复核](supplement/phase_review_in_progress_20261202.json)。[最终结果](RESULTS.md) · [完成台账](COMPUTE_LEDGER.json) · [补充计算台账](SUPPLEMENT_COMPUTE_LEDGER.json)
