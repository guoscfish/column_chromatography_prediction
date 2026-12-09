# V3 实际重训的 Jacobian 核稳定性

复用本地 V3 resume 包内的五 seed Gradient-IVR 自有路径 L429、461、493、525、557、589、621、653 的 40 个状态。每个状态逐项绑定 checkpoint 摘要、fit、selection、顺序 L/U、合法开发 ID、开发预测、latent 及 bank 文件。每 seed 从该窗口一直留在 U 的 2,677 行中，以固定 RNG 抽 256 行作为相同探针，核计算不含响应。对双端点交错的 512×512 行空间 Gram 求中心化对齐 CKA 与前 10 子空间投影重合，对 latent 计算 CKA。每 seed 的 7 个相邻轮是一个序列。迁移中采集的数据与训练随路径变化。

| 重训 | Jacobian CKA | Latent CKA | Jacobian 核 top-10 重合 | 开发 V1/V2 输出变化 RMS，mL |
|---|---:|---:|---:|---:|
| 429→461 | 0.870 | 0.928 | 0.586 | 1.956 / 3.675 |
| 525→557 | 0.875 | 0.967 | 0.660 | 1.850 / 3.045 |
| 621→653 | 0.845 | 0.970 | 0.686 | 1.304 / 2.648 |

表为五 seed 中位数。末段 latent 与主要核方向相对前段更稳定，整体 Jacobian CKA 无单调上升，且其轨迹变化仍可观。开发输出变化随预算大体缩小，可能反映训练支持、误差水平及路径改变。核空间漂移不能单独识别反事实 batch 价值、训练噪声、表示漂移与噪声失配的相对影响。L333、L813、L1229 缺这套同一来源连续 bank 的成对数据，不能用旧快照跨路径拼接为同一状态重训。

[35 个相邻对](../results/gradient_drift/gradient_drift_pairs.csv) · [40 个状态与 SHA](../results/gradient_drift/gradient_drift_bindings.csv) · [图 PDF](../figures/v3_gradient_kernel_stability.pdf) · [复算](../scripts/audit_gradient_drift.py)
