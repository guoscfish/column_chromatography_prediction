# 真实同卡集成与晚期 EMCM-MSE

五 seed 的 L333 比较共用正式 Random checkpoint 作为成员 0，成员 1–9 在 42095 的同一 A100 上补训。K3、K5、K10 使用同一个固定顺序的前缀。20 个冻结状态共记 65 次新增辅助拟合，其中 L333 45 次、L525 和 L1005 共 20 次。L813 另复用同一 A100 Stage B 的 10 个已封存 Hybrid 成员。L813 候选预测来自 A100 封存数组，验证预测在 CPU 重放。无新增主拟合，无测试或未揭示候选真值读取。[运行计划](A100_ENSEMBLE_DIAGNOSTIC_PLAN.json) · [真实成员收据](receipts/a100_ensemble/nested/members.csv)

| K | 数值秩 | 有效秩 | QBC 重采样 Spearman 中位数 | 名义 80% 覆盖 V1 / V2 | Ensemble-IVR B32 代理风险下降 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 2 | 1.94 | 0.836 | 94.3% / 95.0% | 96.6% |
| 5 | 4 | 3.81 | 0.905 | 94.4% / 95.2% | 91.2% |
| 10 | 9 | 8.06 | 0.943 | 94.5% / 95.1% | 77.4% |

表中跨 seed 等权。重采样 Spearman 为每个 seed 的重复中位数再取均值。覆盖率使用固定成员 0 的 q50 和单位观测噪声。K3 与 K10 的 QBC B32 平均有 17.0/32 行相交，K5 与 K10 平均有 20.8/32 行相交。K10 两个互斥五成员子集的平均秩相关为 0.715，B32 相交比例为 37.5%，具体选点仍受成员组成影响。风险降幅以各自后验风险为分母。固定同一个 K10 后验时，IVR、QBC 和逐候选 Gaussian EPIG 的代理风险降幅依次为 77.38%、72.08%、67.75%。五个种子的协方差通过 PSD 检查。验证集曾用于 checkpoint 选择，后验继续保留探索资格。[嵌套前缀比较](receipts/a100_ensemble/nested/prefix_comparisons.csv) · [分组条件诊断](receipts/a100_ensemble/nested/development_joint.csv) · [谱与稳定性图](receipts/a100_ensemble/nested/nested_committee_diagnostics.png)

## L525、L813、L1005 的真实 K3 与 EMCM

| 预算 | K3 Ensemble-IVR B32 代理风险下降 | 同后验 EMCM-MSE B32 代理风险下降 | EMCM 与 Ensemble-IVR 选点交集 | EMCM 批内平均绝对余弦 |
| ---: | ---: | ---: | ---: | ---: |
| L525 | 97.0% | 95.2% | 18.8/32 | 0.506 |
| L813 | 95.5% | 94.7% | 21.4/32 | 0.566 |
| L1005 | 93.8% | 91.0% | 18.2/32 | 0.482 |

晚期 EMCM-MSE 使用同状态 K3 q50 伪标签和原逐行 q50 梯度库。上表的风险在每个状态的同一个经验后验上重放，批内绝对余弦量化梯度方向冗余。该分析未揭示新的实验标签。新辅助拟合的实际训练时间合计 52.6 分钟，计算明细单独记账。[L813 同状态重放](receipts/a100_stage_b/l813_pool_replay/receipt.json) · [L525/L1005 联合后验](receipts/a100_ensemble/late_k3/ensemble_risk.csv) · [EMCM 全池排序](receipts/a100_ensemble/late_emcm/pool_rankings.csv) · [EMCM 选点与方向](receipts/a100_ensemble/late_emcm/summary.csv)
