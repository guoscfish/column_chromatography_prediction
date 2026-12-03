# 冻结状态诊断

使用五个 seed 的 Gradient-IVR 和 Core-set 自有 L333、L525、L813、L1005、L1229。50 个状态全部复现原有序 B32。Gradient-IVR 的 25 个状态逐候选核对 archived singleton scores，L333 两种参考的分数和有序 B32 完全重合。L333 的原 Gradient-IVR bank 来自 A100 Stage A，latent 来自 checkpoint 相同的 V3 共同起点。后续预算使用原方法当前 checkpoint 的 bank。另对 V3 Fixed Chemical32 的 180 批全部独立重放，接受 ID 及顺序逐批相同。[五种子回执](receipts/frozen) · [化学回放](CHEMICAL_REPLAY_FULL.json)

## Fixed-U0 Gradient-IVR

| 预算 | B32 交集，中位数 | Jaccard，中位数 | 单点 Spearman，中位数 | 使用 U0 评估的风险改善 | 使用当前 U 评估的风险改善 |
|---|---:|---:|---:|---:|---:|
| L333 | 32 | 1.000 | 1.000 | 0.000% | 0.000% |
| L525 | 32 | 1.000 | 0.999 | 0.000% | 0.000% |
| L813 | 29 | 0.829 | 0.972 | +0.025% | −0.051% |
| L1005 | 21 | 0.488 | 0.964 | +0.161% | −0.232% |
| L1229 | 15 | 0.306 | 0.934 | +0.250% | −0.197% |

风险改善以 Current-U 的 B32 在同一评估目标下的风险为分母。矩阵谱与 Frobenius 差、原始风险和各 seed 批次可独立复核。L525 的另一路 Cholesky 直接重算在五个 seed 和两个目标上的最大风险误差为 `2.74e-13`。[逐状态风险](diagnostics/fixed_ivr_risk.csv) · [参考矩阵谱](diagnostics/frozen_reference_spectra.csv) · [排序与重合图](diagnostics/fixed_ivr_rank_overlap_risk.png) · [Cholesky 回执](local_l525_ivr_crosscheck.json)

在 Gradient-IVR 自有 L1229，当前 U 与 U0 的边际 total variation 中位数为分子 11.43%、EA fraction 5.05%、样品体积 2.31%。Core-set 对应为 8.12%、2.19%、4.00%。四类实验条件及分子分布均保留在逐 seed 表。[分布偏移图](diagnostics/reference_distribution_shift.png) · [逐状态分布](diagnostics/reference_distribution_shift.csv)

## Facility Location 与融合

Core-set 自有 25 个冻结状态上，Latent-FL-Fixed 相对 Core-set 的当前 U 平均 latent 距离中位数下降 8.00%，最坏距离中位数上升 65.07%，批内位于初始当前 U 距离 p95 之外的比例中位数下降 53.125 个百分点。按相同定义逐状态记录 p90、分子和条件对。[五种子覆盖差](diagnostics/facility_vs_core.csv) · [批次](diagnostics/frozen_batches.csv) · [严格条件对](diagnostics/frozen_pairs.csv)

等权 U0 中已经采集的参考行对 FL 的边际收益恒为零。初版全矩阵实现有四个状态更换了一项选点。当前生产实现移除零贡献行后统一按当前候选顺序计算，再恢复权重与零行。最终生产实现的 50/50 个状态均通过完整 B32 顺序与逐候选比例关系的精确验证。[等价性回执](diagnostics/facility_equivalence.json)

同一环境、同一 latent 和相同 FL 上，alpha=0.75 相较纯 latent FL 在 50/50 个冻结状态改善了当前 U 的化学平均覆盖距离，恶化了 50/50 个状态的 latent 平均覆盖距离。以选前均值为分母，两个指标的中位数变化分别是 +8.48 和 −8.16 个百分点。此结果量化互补与代价，没有新的训练标签效能结论。

L813 冻结状态上的 CPU selector 时间中位数约为 Core-set 0.038 秒、Latent-FL-Fixed 0.682 秒、alpha=0.75 Fusion FL 0.673 秒。离线网格共享一次几何，训练流水线成本会分别记录梯度提取、拟合、选择与 I/O。[逐批指标](diagnostics/frozen_batches.csv) · [内存与计算基准](COVERAGE_BENCHMARK.json)
