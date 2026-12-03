# 运行进度

本研究的起始基线为 `62aec75b1b37f0abf0b8c0e2ade9fd7b47552713`。V4 工作在独立研究目录与独立 GPFS 根。报告时区为 Asia/Shanghai。

| 工作项 | 最新已核验状态 |
|---|---|
| 数学与回归 | 162 条 V4、V2、V3 与 block-IVR 测试通过。 |
| 冻结重放 | 50/50 历史 Gradient-IVR / Core-set 状态与 180/180 Fixed Chemical 批次有序精确复现。最终 FL 实现 50/50 个状态的 Current-U 与 U0 B32 对齐。 |
| GPU 资格 | 当前物理 A100 在五个 Random L685 复拟上全部通过，tensor-state 全部一致。 |
| PureLLM | 5 个 L1485 轨迹，185 个 checkpoint，180 个接受批次。7 种方法共 1,260 个统一行为记录，五批 Phase D 输入已封存。 |
| Phase A | 2026-12-02 21:46 的最后一个已取得状态回执记录 28/120 个主拟合。 |
| Phase B | 10/10 个 L813 anchor 通过；75 次主拟合排在 A 后，由同一物理 GPU 串行执行。 |
| Phase D | 五个真实首批已验证，五次重放拟合排在 B 后。 |
| Phase C、E | 等预注册的同卡效果与概率资格。 |

GPFS 根为 `/1/column_chromatography_prediction/numerical_al_v4_method_improvement_20261202`。后台 launcher PID 为 `2236`，阶段 A worker PID 为 `2384`。最新状态来自 `paired_runs/<UUID>/phase_A/status.json`，执行日志为 `paired_launcher.log`。作业与 SSH 会话独立。当前容器没有公开剩余租期。历史 IVR 每轮采集的实测中位数约 313 秒，完整配对需要数小时。

首次硬件预检读取到不同散列的旧 release，首次 Stage A 离线重放也遇到两种 L/U 哈希口径。两项均在 V4 中改为与归档精确绑定的入口后恢复。资格回执与重放结果由后续独立成功作业产生。作业错误和重试日志存于各自 GPFS 运行目录。[配置](FROZEN_CONFIG.json) · [本地运行快照](receipts/phase_A_status.json)

## 2026-12-03 归档核对

原 EIT SSH 端口关闭连接，两个已配置的备用入口均未通过已有主机指纹校验。归档以最后一次可验证的运行状态为准。Phase A 的回执显示 28/120，当时 Phase B/D 仍在原队列。A/B/D 最终完成回执尚未取得。正式训练结果页保留 12 月 2 日 20:59 已导出的真实逐轮快照，未将后续状态计数当作指标或配对结果。Phase C/E 继续 Hold。[最新已保存状态](supplement/phase_review.json) · [阶段结果](RESULTS.md)

`DELIVERY_RECEIPT.json` 记录补充机制工作之前的初版交付。后续研究文档和计算见 [补充台账](SUPPLEMENT_COMPUTE_LEDGER.json)。
