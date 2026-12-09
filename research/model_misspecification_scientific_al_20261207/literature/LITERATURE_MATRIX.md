# 文献对照

公开文献按原论文或作者预印本核对，检索截止 2026-12-07。

| 方向 | 已有工作 | 4g 拟议区别及尚需证据 |
|---|---|---|
| 局部线性与特征学习 | NTK 研究给出特定极限下的函数空间训练描述，lazy training 研究描述缩放和训练机制如何影响核近似。 [Jacot et al.](https://papers.neurips.cc/paper_files/paper/2018/file/5a4be1fa34e62bb8a6ec6b91d2462f5a-Paper.pdf) · [Chizat et al.](https://arxiv.org/abs/1812.07956) | 针对此处有限宽、联合损失、固定初始化完整重训，需实际检验残差条件均值并加入 warm-start 和同数据控制。 |
| 目标导向预测设计 | A-GOODE 为目标函数量后验方差的 trace 最优设计。EPIG 以目标预测的信息增益为目标，强调参考分布。 [Attia et al.](https://arxiv.org/abs/1802.06517) · [Bickford Smith et al.](https://arxiv.org/abs/2304.08151) | 已知条件对的目标算子和固定参考属于应用。将未见证的条件结构转换为可证伪、可纠正的验证任务仍需真实对照。 |
| 模型失配中的代表性与稳健设计 | 有工作比较设计分布与测试分布、失配引起的偏差放大，另有基于校准差异或稳健优化的设计。 [Tang et al.](https://proceedings.mlr.press/v300/tang26d.html) · [Feng](https://dspace.mit.edu/entities/publication/4167bf5a-d217-4ad8-9d2e-e81a405a68e2) · [Attia et al.](https://epubs.siam.org/doi/abs/10.1137/24M1667543) | 固定参考或更换采集权重都已有基础。可检验贡献是何种后验逆序来自目标分布，何种来自局部模型不可学习的响应。 |
| 模型 discrepancy | 校准框架已有加性 discrepancy，后续工作指出校准参数和 discrepancy 的识别困难，并有直接主动学习 discrepancy 的 BED。 [Kennedy and O’Hagan](https://www.asc.ohio-state.edu/statistics/comp_exp/jour.club/KennedyOHagan_2002.pdf) · [Tuo and Wu](https://epubs.siam.org/doi/10.1137/151005841) · [Yang et al.](https://doi.org/10.1016/j.cma.2025.118198) | 条件对然差与不可表达轴可作负对照。需独立量化测量、偏差和更新的贡献，并在目标预测风险上复验。 |
| LLM 与 BO | LLINBO 结合 LLM 和统计代理，LGBO 将 LLM 提议转为区域先验，GOLLuM 将语言表示与 GP 边际似然联合用于实验优化。 [LLINBO](https://arxiv.org/abs/2505.14756) · [LGBO](https://arxiv.org/abs/2605.17976) · [GOLLuM](https://www.nature.com/articles/s42256-026-01283-z) | 领域语义或后验辅助的结合已有先例。仓库 GP/表示研究的未达概率门槛也限制在冻结实现及目标。 |
| LLM 假设与实验闭环 | BMD 提议函数模型族，再用联合信息设计实验。MDA 面向机制世界模型并用 Bayesian 推断与价值评估。POPPER 以可测推论和序贯否证评价假设。 [BMD](https://arxiv.org/abs/2610.25747) · [MDA](https://arxiv.org/abs/2608.09696) · [POPPER](https://arxiv.org/abs/2502.09858) · [BED-LLM](https://arxiv.org/abs/2508.21184) · [Piriyakulkij et al.](https://arxiv.org/abs/2402.06025) | 让 LLM 提出假设、数值模块选择实验已有直接先例。若能用同候选科学规则对照证明增量、跨分子真实重训纠偏并提高 Row 预测效率，才有证据主张较窄的机制贡献。 |

目前可主张的结果是这个色谱预测任务中“梯度风险减量与真实重训收益存在具体逆序”的工件绑定证据，以及低维代理、物理差值和真实主模型更新可在同一个状态中配对测量。创新性仍待独立验证。仓库的目标导向 EPIG、GP 表示消融和 GOLLuM 适配提供了现成的竞争基线。 [EPIG 真实比较](../../../studies/active_learning/epig_prediction_oriented_v2_20261117/RESULTS.md) · [表示 GP](../../../studies/active_learning/representation_gp_benchmark_20261104/NEXT_STAGE_DECISION.md) · [GOLLuM 适配](../../../studies/active_learning/gollum_adaptation_fusion_20261106/NEXT_STAGE_DECISION.md)
