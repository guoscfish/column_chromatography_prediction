# Phase 1 · 冻结状态

| 范围 | 已取证的状态与结果 |
|---|---|
| A · 同卡记录资格 | seed 157 共同 L333。记录器开启/关闭在 EIT GPU 1 得到相同 tensor-state、checkpoint 字节和 193 epoch 历史。固定归档源模型、终点模型的 q50 均逐行一致。 |
| A · 归档与重放 A0 | 归档同 L333 与新设备重放的 Combined NRMSE 差 +0.000218，归一化端点 MAE 差约 0.025 / 0.0133。两者分别报告。 |
| A · 计算资格 | L333 epoch 10 全池 GPU 逐行 bank 实际耗时 310.3 秒。CPU 分块耗时 65.8 秒，singleton Spearman 0.9999998，B32 30/32，GPU 共同目标逐位相同。两个替换在模型输入相同的行之间交换，只改动了模型未使用的实际流速。逐行梯度仍用原门槛，近似未取得全池等价资格。 |
| B · 短步 Adam | 共同 L333 四批 × 五 seed，以及 N0 自有 L525 一批 × 五 seed，均为历史已揭示 B32。正常 BN 20 步仅 1/25 胜过零更新。 |
| B/C · 合法 prequential 与工作协方差 | 960 条 L525 时已知的先选后揭反馈，分位区间明显欠覆盖，残差端点强相关。全局工作协方差在留后 NLL 中有收益，区域工作协方差结果不稳定。 |
| D · Layer-wise | seed 157 的共同 L333 和 N0 自有 L525，全 U。预测头约 6 倍快，分别与 A0 重合 5/32、6/32。条件梯度在跨预算状态更稳定，主要反映加载条件。独立 CPU 同设备真实重训的预测头配对差为 L333 −0.00197、L525 +0.00568。 |
| E · 批重优化 | 两状态五 seed，共十个全池。1-swap 和 64→32 前进后退均零次达到 1% 增益门槛，无需新增真实拟合。 |

[记录器资格](results/phase1_1iF82M/seed_157/L333/parity.json) · [全池计算资格](results/cpu_stage_cal_n0tLXb/result/equivalence.json) · [共同目标重算](results/cpu_stage_cal_n0tLXb/result/common_gpu_objective.json) · [未入模流速替换](results/cpu_stage_cal_n0tLXb/result/tie_public_conditions.json) · [Adam 与校准结果](MECHANISM_ANALYSIS.md)

## seed 157 L333 · 同一训练内的全池核漂移

EIT GPU 在完整 3,330 行上用逐行梯度提取四个 128 维阶段 bank，各阶段核对齐到同次训练第 93 epoch 的最佳 checkpoint。推断使用相同参数投影、端点尺度及有序 L/U。

| 阶段 | CKA | 单点排序 Spearman | 独立贪心 B32 与最佳重合 | 有效秩 |
|---|---:|---:|---:|---:|
| 10 | 0.2717 | 0.3935 | 0/32 | 8.61 |
| 30 | 0.7002 | 0.7972 | 6/32 | 17.35 |
| 80 | 0.9809 | 0.9719 | 16/32 | 23.43 |
| 最佳 | 1 | 1 | 32/32 | 23.39 |

Epoch 80 已接近最佳核，仍有一半 B32 不同。CPU 全池灵敏度结果与 GPU 核漂移近似吻合，并显示在相同重放权重上，A1 与 A2 仅共同选择 9/32。严格 PE/EA 条件对的差值核比上样量方向更晚对齐。详见完整端点定义、样本计数和数据校验。

[GPU 完整逐阶段图](results/phase1_fast_DaCCU6/exact_full_pool_kernel_drift_seed157_L333.png) · [数值和散列](results/phase1_fast_DaCCU6/exact_full_pool_kernel_drift_seed157_L333.json) · [CPU 全池灵敏度与差值方向](TRAJECTORY_CPU_SENSITIVITY.md)

## seed 157 L333→L365 · EIT 真实冷启动

三组不同 B32 分别在揭示前封存，随后在 GPU 1 按原全量训练合同重训。历史 N0 原终点 0.71889 用作归档参照，主配对采用同设备、同次重放最佳权重的 512 维 A0。

| 采集方法 | Combined NRMSE | Δ vs 同设备 A0 | V1/V2 RMSE（mL） | 与同设备 A0 B32 重叠 | 冷启动训练秒 |
|---|---:|---:|---:|---:|---:|
| 重放最佳 A0 | 0.71557 | 0 | 4.631 / 9.461 | 32/32 | 50.39 |
| A1 核融合 | 0.80436 | +0.08879 | 5.260 / 10.524 | 5/32 | 71.35 |
| A2 后验边际融合 | 0.74882 | +0.03325 | 4.895 / 9.801 | 9/32 | 52.00 |

严格 PE/EA 条件差值的 V1/V2 RMSE 从同设备最佳 A0 的 4.36 / 8.30 mL 升至 A1 的 5.81 / 13.00 mL 和 A2 的 4.70 / 11.38 mL。三组训练峰值分配约 488–493 MB，峰值保留约 585 MB。五份净提取梯度 bank 的总成本约 1,549 秒，含此前保存并复用的 epoch 10 行梯度。共享 bank 后，单方法矩阵选点约 1–2 秒。该 seed 真实训练负结果贯穿总体和严格 PE/EA 评价，阶段稳定性提升与真实收益需要继续分离。

[逐臂指标和成本](results/phase1_analysis/phase1_paired.csv) · [端点严格条件差值](results/phase1_analysis/condition_response_summary.csv) · [批次、揭示回执与原预测](results/phase1_fast_DaCCU6/seed_157/L333/) · [文件校验](results/phase1_fast_DaCCU6/seed157_L333_compact_sha256.json)

N0 自有 L525 的 seed 157 同 L 重放已完成，最佳权重的 tensor-state 与归档一致，最佳 epoch 245，总 345 个 epoch，Combined NRMSE 0.50322。源与已执行的 N0 终点在同设备回放 q50 逐项一致。其后按同轮封存菜单完成 A1/A2 真实重训，结果计入下表。 [L525 资格回执](results/phase1_fast_DaCCU6/seed_157/L525/parity.json)

## 五 seed 夜间完整结果

全部 10 个冻结状态于 2026-12-09 05:11 前完成。A1/A2 各执行 10 次新冷启动拟合。L333 的 replay-best A0 分别使用同设备新拟合。L525 的五个 A0 重现归档模型和同序 B32，且通过历史重放资格，因此复用同批归档终点。

| cohort | 源预算 | A1 平均配对差 | A1 改善 | A2 平均配对差 | A2 改善 |
|---|---:|---:|---:|---:|---:|
| 独立四 seed | L333 | +0.01246 | 2/4 | −0.00072 | 2/4 |
| 独立四 seed | L525 | +0.00925 | 2/4 | +0.01318 | 1/4 |
| 独立四 seed | 两预算 | +0.01085 | 4/8 | +0.00623 | 3/8 |
| 含机制 pilot 的五 seed | 两预算 | +0.01902 | 4/10 | +0.00994 | 3/10 |

差值为候选减登记录用的 A0，越低越好。对照的资格实质影响解释。五个 L333 的 replay-best 与历史 A0 只共享 3–9/32 个候选，且均未通过历史重放敏感度门槛。把未经资格确认的 L333 历史 N0 作为主对照，会将 A2 的独立八状态平均差由 +0.00623 改为 −0.00421，改变推进结论。归档对比保留在同一 CSV 供敏感性检查。

十个状态的固定 16L+64U 探针中，epoch 10、30、80 到最佳权重的核 CKA 中位数为 0.145、0.583、0.979。用共同 replay-best A0 风险矩阵对每个冻结菜单的三臂排序，实际冷启动收益顺序在 30 个成对比较中 18 次一致、12 次相反。每个菜单的三项比较彼此相关。独立状态的严格 PE/EA V2 差值误差相对 A0 在 L333 平均上升 0.23 mL（A1）和 0.92 mL（A2），在 L525 则下降 0.22 和 0.38 mL。该局部改善与两臂晚期总体 NRMSE 的平均恶化同时存在。

[完整配对 CSV](results/phase1_analysis/phase1_paired.csv) · [各 seed 配对图](results/phase1_analysis/phase1_paired_effects.png) · [各状态核漂移](results/phase1_analysis/kernel_drift.csv) · [同一代理目标下的排序](results/phase1_analysis/within_state_proxy_agreement.csv) · [条件对比](results/phase1_analysis/condition_response_summary.csv) · [GPFS 同步与算力回执](results/phase1_fast_DaCCU6/completed_gpfs_transfer_receipt.json)
