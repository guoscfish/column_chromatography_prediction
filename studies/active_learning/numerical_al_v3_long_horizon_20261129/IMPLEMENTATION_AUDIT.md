# V3 数值实现审计

## 共同训练和封存合同

每个 seed 的成员 0 始终按 `seed + 2,000,003` 独立初始化，训练 RNG 为 `seed + 3,000,017`。正式路径复用已验证 CUDA adapter 和训练循环。Adam `lr=0.001`，batch 2048，weight decay 0，最多 1,000 epoch，patience 100，validation combined NRMSE 首个严格最小值选 checkpoint。模型、原物理单位的损失和 FP32 IEEE 确定性设置延续 V2。描述符、上样及洗脱条件 scaler 来自 outer-train X，固定使用对应 L333 标签的 V1/V2 总体标准差评价及归一化采集信号。

运行器通过当前 U 的 sample ID、canonical row 和有序位置做三重映射。先封存独立选择回执再使当前 B32 的标签进入合法训练 store。图中的测试标签维持零哨兵，阶段报告只比较开发验证。原 V2 Stage C 的决策、其他未启动方法与历史测试输出独立保留。

## 方法调用链

| 方法 | 复核结论 |
| --- | --- |
| Gradient-IVR | `(1,4)` 是六输出中的两个 q50。对同一稳定顺序的可训练参数，两端点应用同一个 CountSketch 映射，512 维，映射种子 `outer_seed + 4,000,037`。`J` 逐端除固定 L333 σ，先验精度 `I`、独立观测误差 `I`、端点风险权重 `0.5/0.5` 都沿调用传入。Cholesky 构造 `I + J_LᵀJ_L`，候选和均匀参考均为当前 U，参考集合在一个 B32 内固定。Woodbury 条件更新逐步核对风险差与选择分数，并独立直接重算最终协方差。V3 不引入 RMS 重标定。 |
| Hybrid K3 | 第 0 个成员是当前主模型最佳验证 checkpoint，另两个成员按原合同重新拟合。两个 q50 的集成分歧按 L333 σ 缩放，稳定排序后取 `ceil(0.25 × |U|)`，至少 32 个。用成员 0 当前 128 维 latent，在 shortlist 中以全部当前 L 为起始中心作 farthest-first，U 的稳定顺序用于平分。主指标是成员 0 单独的推断。 |
| CW-LCMD | 归档 CUDA adapter 将最优验证 checkpoint 绑定到 `[L,U]` 的 canonical 顺序和各批完整参数梯度。用 L333 的 center/width scale、固定 512D CountSketch、全部当前 L 和最近中心的平方距离和运行 LCMD-TP。平分时近中心用输入顺序，簇和批次同样确定性排序。原 Stage A 调用的是历史 `lcmd_tp_select`，不是 V2 旁支中的 `lcmd_tp_v2`。 |
| Core-set | 当前主模型重新加载的最佳 validation checkpoint 提取 128 维表示。`extract_representations` 拒绝 canonical 顺序漂移，以每个当前 L latent 为起始中心，以平方欧氏距离执行确定性 farthest-first。 |
| Random32 | 从 seed 原 U0 生成同一预定 permutation，并取对应绝对轮次的 B32 切片。前 15 个历史起始批次均逐点等同于原 permutation 的对应切片。 |
| Fixed Chemical Coverage | 按结构、分子描述符、实验条件等权组合处理 `[L,U]` 的协变量，用当前 L 作起始中心。当前 L 的动态标准化与 L333 固定尺度作为离线对照分析，正式路径沿用动态尺度。 |

## A．确认的实现问题

- CW 的实际 legacy `lcmd_tp_select` 在剩余点的簇分数全为零且靠前的中心为空时，`argmax` 会落在空簇并报错。训练中心 `[0,1]`、剩余候选 `[1,1,1]` 复现。V2 的 `lcmd_tp_v2` 将并列比较限定在占用簇，可通过该边界用例。历史 A100 CW 的 15 个已封存外发批次均实际完成，错误路径会显式抛异常，因此没有证据表明历史有效批次被静默改写。V3 连续轨迹保留原实现。若该异常在正式续跑出现，保留选择和梯度证据并阻断受影响轨迹，等待对修复及新轨迹边界的审定。
- 历史 `random_round_batch` 封装仅允许 21 个选样轮次。这覆盖本轮到 L1005，对将来的 L1485 则会提前拒绝。扩展须继续沿相同完整 permutation 分片，并单独冻结 L1485 的续跑授权和终点，不可在中途重新生成剩余 U 的随机顺序。

## B．数学正确但有科学局限

- Gradient-IVR 集中于当前 U 的线性化设计目标。旧开发诊断中正式梯度方案的名义中央 80% 区间覆盖为 98.70%–99.28%，未通过概率资格。精度矩阵、条件风险和直接重算的数学正确性支持探索性策略评价。尚无基于独立开发数据的概率校准，也没有分离模型偏差与真实测量噪声。
- K3 经验协方差秩至多 2，集成分歧和 latent 覆盖仅是代理。相近 K 的排序和批重叠不能证明未来选样效果，或证明一个方法在自己轨迹上的优势来自单一机制。
- CW、Core-set、Fixed Chemical 的分数目标各异。CW 的条件响应敏感性、latent 成熟度和新分子覆盖可能随预算改变。验证结果能评价策略，固定同状态的用例能说明选择差异，两者均不能单独识别因果机制。

## C．待验证的改进

梯度噪声重估、异方差、RMS 重新标定、混合表示或更大的委员会均作为独立有成本的敏感性实验。现有窗口的领先或落后不作为替换方法定义或自动停止 L813 后续的理由。验证集同时用于 checkpoint 和历史方法探索，最终正式泛化声明仍需另行冻结的独立样本。

## D．只影响效率的问题

Gradient-IVR 要对当前模型创建每轮一次 `[L,U]` 梯度库，两个端点共享一次 row forward 后计算 VJP；分数更新依赖当前协方差，不在每个 greedy 步重提梯度。下一轮参数和训练样本顺序改变，不能直接复用上一轮梯度库。V2 batched VJP 全池与选样资格未通过，V3 继续使用 row oracle。已有同模型、同顺序、同尺度、同代码并匹配设备的 Artifacts，可按 SHA 复用做诊断。类间不同 checkpoint 的 latent、候选预测或梯度不能因预算相同而混用。

本地覆盖归档准入、LCMD 和后验的 26 项测试通过。在准入用例中，固定 5 个 split 的角色和样本数，重放已选 B32，拒绝重复候选、越界标签、同集合不同顺序及篡改的选点 CSV，并复现 legacy CW 的退化输入行为。

[V2 方法定义](../numerical_al_v2_20261127/METHOD_DEFINITIONS.md) · [梯度资格回执](../numerical_al_v2_20261127/GRADIENT_QUALIFICATION.md) · [后验及数值稳定性](../numerical_al_v2_20261127/LATE_POSTERIOR_DIAGNOSTICS.md) · [嵌套集成检查](../numerical_al_v2_20261127/NESTED_A100_DIAGNOSTICS.md)
