# 训练收益机制

## 真实标签有限步 Adam

五 seed 的共同 L333 各有四个不同 B32，共 20 个已揭示且有归档冷启动终点的案例。使用同一原始损失、学习率、RNG、L333 尺度和原全批次，独立初始化 Adam。有限步训练在本地 CPU 执行，与历史 GPU 冷启动终点比较。开发标签只用于事后算误差和真实收益。

| 更新近似 | 中位真实更新误差 | 优于零更新 | 更新 RMS 比中位数 |
|---|---:|---:|---:|
| 零更新 | 0.3758 | — | 0 |
| 静态 Jacobian | 0.5779 | 0/20 | 1.447 |
| 正常 BN Adam 1 步 | 1.5829 | 0/20 | 3.889 |
| 正常 BN Adam 5 步 | 0.7669 | 0/20 | 1.889 |
| 正常 BN Adam 20 步 | 0.6558 | 1/20 | 1.652 |
| 冻结 BN 统计 Adam 1 步 | 47.8032 | 0/20 | 117.635 |
| 冻结 BN 统计 Adam 20 步 | 1.2107 | 0/20 | 2.999 |
| 正常 BN Adam 20 步减去同 L 更新 | 0.8728 | 0/20 | 2.028 |

正常 BN 20 步的 V1/V2 方向余弦为 0.355/0.343，静态近似为 0.350/0.379。正常 BN 1、5、20 步在同状态菜单的五 seed Spearman 中位数分别为 −0.4、+0.4、0.0。20 步选择的中位 NRMSE regret 为 0.0248。冻结 BN 统计五步的中位 Spearman 为 +0.5，20 个更新误差仍全部大于零更新。每 seed 菜单四个 B32。

冻结统计后第一步的严重过冲也出现在同 L 控制，中位更新误差 50.99。它测到冻结 BN 后继续训练的失稳。先前只改 batch 上下文的实验直接证明了 BN 机制，L333 混入 B32 时，参数更新前旧行的标准化 q50 RMS 变化为 0.208/0.207。当前证据无法量化原冷启动失配中 BN 的比例。有限步 Adam 的同 L 匹配差也缺乏稳定排序，B2/B3 暂停。

[逐案例](results/adam/per_case.csv) · [逐 seed 排序及 regret](results/adam/per_seed_menu_ranks.csv) · [热启动匹配批次](results/adam/archived_warm_comparison.csv) · [步数误差图](results/adam/adam_update_error.png) · [代理与真实收益图](results/adam/proxy_vs_real_gain.png)

## 表征、批次和错设

全池分层、批量优化和归档对照保留逐行数据。预测头在同设备 CPU 两个冻结状态真实重训中，一次小幅改善，一次小幅恶化；进入正式 GPU 五 seed 前仍需独立配对。固定 Current-U 目标的换点和前进后退均未达到 1% 内部门槛。严格 PE/EA 开发条件对上，静态更新的幅度惩罚大于方向收益，冷启动重训则平均改善差值平方误差。

[分层结果](LAYERWISE_RESULTS.md) · [批量优化](BATCH_REOPTIMIZATION.md) · [错设分析](MISSPECIFICATION_ANALYSIS.md) · [归档对照](ARCHIVED_CONTROLS.md)

## N0 自有 L525 与合法情景

已补齐五个 N0 自有 L525→L557 匹配批次。源和终点 checkpoint 均与最新 N0 五 seed 台账核对。正常 BN 20 步的中位更新误差为 0.7090，零更新为 0.2179，五个案例都更差。正常 BN 20 步减去同 L 对照的中位误差为 1.0740。每 seed 只有一个已执行 N0 批次，因此该设计只校验预测更新误差。

从同一 N0 路径 L333→525 回收 30 个选前冻结的 B32 和对应历史已揭示反馈。五 seed 各 192 行。q10–q90 在这些历史选中行的端点覆盖范围为 V1 24.5%–61.5%、V2 14.1%–74.5%，两个端点的标准化 q50 残差相关为 0.808–0.899。区间覆盖不足且种子间波动大，联合残差结构明显。N0 选择产生的条件与分子分布偏移见单独支持表。用于 L525 的联合残差情景需要分组及目标支持校验。L333 缺少此类同轨迹历史反馈。

[自有 L525 逐案例](results/adam_l525/per_case.csv) · [历史反馈覆盖与残差](results/prequential/qualification.csv) · [历史选点与当前 U 的支持差异](results/prequential/support_shift.csv)

## 更新幅度校准

仅用 seed 157 的四个历史 L333 B32 及其线性和冷启动预测差，拟合两端点独立缩放系数 0.226 / 0.265。系数拟合无需开发真实标签。其余四个 seed 的 16 个案例使用冻结系数，中位更新误差由静态 0.5494 降至 0.3526，14/16 优于零更新。四个 seed 的批内菜单 Spearman 均为 +0.4，原静态分别为 −0.4、−0.8、−0.4、−0.4。缩放后两个菜单选中最低误差批次。四 seed 中位 regret 由 0.0699 降至 0.0069 NRMSE。跨 seed 共用原任务开发支持，其选择历史相互关联。

这项干预改善了事后函数更新和菜单排序，保留原方向。估计仍使用已获历史 B32 的真实残差，不能直接给在线未揭示候选预测训练收益。在线候选须再通过合法的端点联合场景和当前 L 内独立风险资格。

[逐样本更新配对统计](results/linear_update_shrinkage/paired_updates.csv) · [菜单排序与 regret](results/linear_update_shrinkage/paired_rank.csv) · [冻结校准系数](results/linear_update_shrinkage/receipt.json)

## 工作协方差资格

以已经合法获得的 N0 prequential 残差，在前四批拟合、后两批留时验证，并从训练去除与留后集合重叠的分子。保留同一全局均值，比较单位工作协方差、全局双端点协方差、按 PE/EA 三段收缩的双端点协方差。全局比单位在五个 seed 的留后 Gaussian NLL 均低。区域协方差相对全局的 NLL 差为 −0.1013、+0.0066、−0.0102、−0.0198、+0.0091。该结果限定于已选择反馈的目标分布，未识别测量噪声或验证跨行后验与真实改善，因此区域 C1 暂留资格层。现有 C2 证据不足以将高误差与可学改善区分。

[留后测试及成对差](results/working_covariance/paired_nll.csv) · [协方差和支持台账](results/working_covariance/receipt.json)

### 跨预算复验

将 L333 的冻结系数直接用于其余四个 seed 的 N0 自有 L525→L557 已执行批次。使用原 V3 GPU 选点 bank、早先封存的逐行开发 Jacobian 和实际 B32。缩放后四批均优于零更新，三批优于未缩放线性近似。每 seed 仅一批，跨预算菜单排序留待独立反事实验证。

[自有 L525 缩放配对](results/linear_update_shrinkage/late_transfer.csv) · [跨预算工件绑定](results/linear_update_shrinkage/late_transfer_binding.json)

### 校准批次构成

从 seed 157 逐一省略一种历史批次，再复算独立四个 seed 的 16 个案例。四种设定均为 16/16 优于未缩放更新，13–16/16 优于零更新。各设定保留相同的菜单首名，seed 2357 的完整排序在两种省略下变差。结果支持继续研究幅度校准并独立验证菜单排名。 [批次类型省略检验](SHRINKAGE_SENSITIVITY.md)
