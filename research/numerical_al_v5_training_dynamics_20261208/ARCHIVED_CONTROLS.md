# 归档对照的 L333–653 共同窗口

从 Numerical V3 已封存的逐轮表截取 L333、L365 至 L653 的 11 个完整预算点。六种方法均有 5/5 条完整曲线，初始 checkpoint 每个 seed 跨六臂字节相同。V3 沿用 V2 同卡 Stage A 的已核验起点与连续结果。逐个核对当前科学 Agent N0 与 V3 Current-U 的共 55 个节点，在两个 N0 来源记录上各 55/55 的 checkpoint SHA-256、Combined NRMSE 和 V1/V2 RMSE 都完全一致。该核验给 V5 提供无需重复计算的历史数值基线候选。与任何 V5 新拟合组成正式无混杂配对还需要该设备和运行合同的资格收据。[V3 连续性核查](../../studies/active_learning/numerical_al_v3_long_horizon_20261129/CONTINUATION_AUDIT.md) · [N0 原始节点](../scientific_active_learning_agent_20261207/results/n0_h2_l653_42030/per_round.csv) · [输入和输出散列](results/archived_controls/run_receipt.json)

| 历史对照 | L333–653 AULC | L653 NRMSE | ΔAULC 对 Current-U | ΔL653 对 Current-U | AULC 低于 Current-U 的 seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current-U Gradient-IVR | 0.526121 | 0.409705 | 0 | 0 | — |
| Core-set | 0.530270 | 0.410532 | +0.004148 | +0.000827 | 3/5 |
| Hybrid K3 | 0.533453 | 0.404522 | +0.007332 | −0.005183 | 2/5 |
| CW-LCMD | 0.545951 | 0.440913 | +0.019830 | +0.031208 | 2/5 |
| Fixed chemical | 0.639294 | 0.570377 | +0.113173 | +0.160671 | 0/5 |
| Random | 0.680536 | 0.618054 | +0.154415 | +0.208349 | 0/5 |

AULC 为原 Combined NRMSE 对标签预算的归一化梯形积分。细线对应 seed，粗线对应五 seed 等权均值。配对图中每个圆点对应一个 seed，菱形标记平均差。完整 CSV 保留逐轮 V1/V2 RMSE、R²、checkpoint 和归档来源，以及每 seed 的 AULC、终点和配对差值。[逐轮 CSV](results/archived_controls/per_round.csv) · [逐 seed 配对 CSV](results/archived_controls/per_seed_paired.csv) · [五 seed 学习曲线](results/archived_controls/learning_curves.png) · [AULC 与终点配对图](results/archived_controls/aulc_endpoint_paired.png) · [复算脚本](archived_controls.py)

## 实验类型与计算成本

V4 严格条件对表给出六条 V3 路线各 50 个已接受 B32。逐个验证选前 checkpoint 和有序选点哈希。按每批严格同分子、单条件轴改变的对数作图，分别保留已标注锚和批内对。一个样本可以参与多条边。Current-U、Hybrid、Core-set 和 CW-LCMD 的严格边均为 PE/EA，每批平均 22.22–26.58 对。Fixed Chemical 和 Random 分别平均包含 5.08 和 6.80 对样品量变化。六臂该窗口都未选出载样溶剂体积的严格对。该图描述历史选择行为，关联的纠偏效果需同状态真实对照验证。[逐批逐轴 CSV](results/archived_controls/strict_experiment_pairs.csv) · [实验类型分布](results/archived_controls/experiment_type_distribution.png)

计算比较限定六臂都有已归档采集计时的 L429–653。每步用源状态采集墙钟加下一状态主模型训练时间；辅助时间保留为计时列，避免与采集时间重复相加。Core-set、Hybrid K3、Current-U 的五 seed 平均时间分别是 6.3、17.6、41.4 分钟，AULC 分别是 0.470、0.473、0.474。时间反映旧提取器与该运行环境，AULC 从各路线自有 L429 计算，同时包含更早选样的影响。[逐轮计时](results/archived_controls/cost_per_round.csv) · [逐 seed 成本与 AULC](results/archived_controls/cost_per_seed.csv) · [成本与样本效率图](results/archived_controls/cost_vs_sample_efficiency.png) · [复算脚本](archived_behaviors.py) · [散列](results/archived_controls/behavior_cost_run_receipt.json)

补充共同阈值描述选用 Combined NRMSE 0.50。按离散已观测预算找首次达标，L653 仍未达标的 seed 右删失，记录逐 seed 分母，无插值。这个阈值是档案描述项。 [共同阈值表](results/archived_controls/threshold_L653_050.csv)
