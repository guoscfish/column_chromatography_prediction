# 冻结状态诊断

五个 seed 的 CUDA Random L333、L525、L813、L1005 共 **20 个状态**。对每个状态逐项校验 L/U 顺序、状态和权重哈希、数据哈希、原始训练配置及 L333 scales，与 Git 中历史归档回执核对后在 CPU 推理。L333 另绑定 10 个历史 Hybrid 辅助成员，用每 seed 的历史 member 0 加 member 1/2 得到真实 K3。所有 20 个状态的基准输出和机制数据见 [state_diagnostics.csv](frozen_results/state_diagnostics.csv)。

## 梯度与表示

每 seed 预固定 16 个 L、64 个 U。精确全网逐图 Jacobian 与末层 Jacobian 均由同一 CUDA checkpoint 计算。对每个尺寸使用三个预固定映射。以下为标准化原端点几何下的中位数。相对 regret 使用精确 Jacobian 的 IVR 风险，分母为同一参考上的精确贪心风险降幅。精确贪心是可复现对照，数值很小的负值按原结果保留。

| 表示 | Joint Gram 相对误差 | 距离相对误差 | IVR singleton Spearman | IVR B32 overlap | 精确目标相对 regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| 末层 | 0.998 | 0.998 | 0.483 | 0.688 | 0.0416 |
| CountSketch 512 | 0.110 | 0.063 | 0.981 | 0.938 | 0.0001 |
| CountSketch 1024 | 0.060 | 0.038 | 0.992 | 0.969 | 0.0001 |
| CountSketch 2048 | 0.051 | 0.027 | 0.996 | 0.969 | <0.0001 |

512 的最大子集相对 regret 约 0.21%。末层替换的探测范围是本模型当前最后一个线性层，其几何和可训练坐标显著不同。中心宽度与输出白化的逐 seed 及映射结果见 [梯度数值表](frozen_results/gradient_approximation.csv)、[B32 清单](frozen_results/gradient_lcmd_batches.csv)和[误差图](frozen_results/gradient_approximation.png)。75% overlap 历史门槛保留原地，当前比较依据包含 Gram、距离、排序及风险。

L333 完整 L/U 的五个 512D 梯度 bank 共耗 CPU 220.9 秒，未做 CUDA 内核计时。完整 U 上 Raw Gradient-IVR 提议批的代理风险降幅约 63.5%–67.0%，直接协方差核对的最大绝对误差为 (1.27	imes 10^{-13})。同一 bank 的 EMCM-MSE 批内方向绝对余弦约 0.42–0.71。实测六输出 EMCM-Quantile 与 MSE 的 64 候选子集的打分 Spearman 为 0.927–0.970，B32 平均相交比例 0.90。见 [EMCM 结果](frozen_results/emcm_summary.csv)和[逐候选分数](frozen_results/emcm_scores.csv)。

A100 和新双 3090 已通过每卡 8 行的 CUDA VJP 对照。GPU 小样本计时、显存与误差见 [硬件验证](HARDWARE_COMPATIBILITY.md)。两次 3,330 行 RTX 3090 整池验证显示批处理约快 2.7–2.9 倍，未保持预冻结矩阵误差和有序 B32 门槛。正式选择入口保留逐行 oracle。

## Top25% 与固定化学比较

在五个 L333 状态里，初始 latent 最近中心距离最大的 32 行有 0–5 行落在 Top25% 以外。K3 后验上单点 IVR 前 32 和条件化 IVR B32 在五个状态均由 Top25% 覆盖，受限与全池选择完全一致。K3 的极低秩限制了结论范围。

同一 L333 上，固定化学 core-set 的平均新分子数为 21.4，latent core-set 为 4.2，历史 Hybrid 为 5.0，全池秩和 Hybrid 为 6.8。固定化学选点使用额外的实验条件距离，几何覆盖证据不提供 QGeoGNN 误差收益。其余 15 个较晚状态完成结构、latent、条件融合和 Core-set 冻结诊断。较晚状态已完成全网梯度和 latent BLR 后验筛查。L525、L813 和 L1005 的真实匹配 K3、集成后验与 EMCM-MSE 均已完成五 seed 同状态诊断。见 [选择清单](frozen_results/representation_batches.csv)和[覆盖图](frozen_results/representation_coverage.png)。

2026 年 11 月 28 日补跑了五 seed 的 L525、L813、L1005 共 15 个冻结状态。原始 Gradient-IVR 的 B32 平均代理风险降幅依次为 52.18%、41.67%、36.51%。三个预算上的条件与边际误差仍属于开发集证据。[复核报告](LATE_POSTERIOR_DIAGNOSTICS.md) · [验证工件](late_posteriors/receipt.json)

[真实集成与 EMCM](NESTED_A100_DIAGNOSTICS.md)
