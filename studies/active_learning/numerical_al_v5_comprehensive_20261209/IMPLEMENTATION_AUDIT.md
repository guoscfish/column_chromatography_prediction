# 历史实现审计

以正式 4g row-level 分割、五个固定 seed 和 B32 为准。对照正式训练入口、选择器和可重放工件，分别记录实现问题、统计假设和实验资格。

| 对象 | 代码审计与独立检查 | 对 V5 的影响 |
| --- | --- | --- |
| Gradient-IVR | V2 的 `gradients.py` 用全网络 q50 的逐行 Jacobian。两端点用同一 CountSketch 投影，梯度各除固定 L333 标准差一次。生产风险使用均匀行权重和端点权重 0.5/0.5。候选按当前 U 的顺序，屏蔽已选行；多步 Woodbury 风险差与直接求逆对照。 | R0 保持生产定义。把 `R=cI` 改写为 `R=I, P₀=cI` 可重放同一有序批次，风险量纲相差 `c`。 |
| Fixed-U0 | V4 `ivr.reference_positions` 将 canonical row index 映射到 L-then-U bank。参考可含已获得标签的原 U₀ 行，候选始终来自当前 U。L333 的参考和候选与 Current-U 完全一致。 | 满足选点、训练与硬件合同的共同前缀可以复用。具体历史重放见 Task C。 |
| Hybrid | 原始 K3 使用 q50 两端点的 L333 标准化人口标准差、稳定 Top25% 和 member 0 的 latent Core-set。成员分别以固定初始化重训，主评价来自 member 0。 | V5 用同一选择器扩到 K5/K10，并按完整有序支持、全部配置和设备资格绑定成员缓存。 |
| Ensemble-IVR | 经验因子为去均值委员会输出除以 `sqrt(K-1)`，使用共享成员轴保留跨行、跨端点相关。观测对候选进行逐批后验条件化；K−1 是秩上限。 | 样本协方差幅度与秩同时变化。不同 K 的代理风险分母各异，排名和真实增量收益须单独评价。 |
| Facility Location | 取参考集平均最近距离下降，候选稳定 tie break。固定参考中已纳入 L 的行已有零距离，远离当前候选不会贡献边际覆盖。 | 参考改变的理论等价性依赖同一距离矩阵、归一化和浮点容差，具体数值差异见 Task C。 |
| Chemical–Latent Fusion | V4 计算分子 Morgan 距离、数值条件差及溶剂不匹配，在同一外部支持上对 latent/chemical 二次距离统一量纲，再用冻结 α 混合。α 端点直接走既有实现，避免不同浮点路径造成伪差。 | V4 正式入口只允许 Fusion FL。V5 为同一几何实现补齐 Fusion Core-set 对照。 |
| Residual IVR | V4 分组 ridge 的训练折未见留出标签，输入的整 L encoder 已经见过这些标签。历史结果适合重放采集敏感性。 | V5 每折从未训练初始化开始，标签折分开用于模型训练、checkpoint 选择、残差协方差和独立评分。缩放参数仅用该折训练中的 L333。 |
| EPIG、EMCM、QBC、Bayesian last layer | V2 Gaussian EPIG 的期望风险为未来观测之间的信息，历史另一条 streaming EPIG 保持了独立端点 GP 的限制。EMCM 使用六输出 pinball 场景梯度范数，独立 top-k 容易累积冗余。QBC 只汇总边际方差。冻住 latent 的 BLR 共轭运算成立，但 head 留出未阻止整 L encoder 训练。 | 历史估计对象与真实主模型重训收益分别记录。重算和使用边界见 [Task E](ACQUISITION_UTILITY_AND_HEADROOM_REPORT.md)。 |

正式训练从冻结初始化重训，用相同 early stopping、评价开发集和 L333 归一化。用于采集的 U 标签由选择回执封存后解锁，正式测试标签保留封存。交叉拟合和历史动作都通过现有受限标签接口使用当轮 L。

硬件比较单列五种子复训资格、参考 checkpoint、增强型晚期匹配以及具体运行合同。已通过的 L365 资格支持部署；历史晚期点能否充当匹配对照仍依赖对应归档资格检查和边界重放。

研究实现放在独立目录。历史冻结配置、结果和 PureLLM 执行路径保留。
