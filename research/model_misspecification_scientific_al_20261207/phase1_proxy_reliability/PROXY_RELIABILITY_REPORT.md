# Gradient-IVR 的共同状态可靠性

**实际验证。** 在相同冻结 checkpoint、seed、B32 预算和开发支持下，较大的完整 Current-U IVR gain 有时对应更差的真实重训结果。六臂修订在 75 个描述性方法对中同向 34、反向 40、并列 1。V4 的 L813 IVR 起点提供另一个设计对比。Current-U 对自身代理目标胜出 5/5，真实单批改善胜出 1/5。方向反转发生在早期和后期状态。外层重复单位是 seed。六臂中的 A/B/C 复用 Task D 对照，V4 L333 的 Current-U 和 Fixed-U0 每 seed 同批。

| 已封存共同状态 | B32 重训记录 | 可评分 | 同向 / 反向 / 并列 | 真实最优相对代理最优的平均 NRMSE 差 |
|---|---:|---:|---:|---:|
| Task C · L333 单点替换 | 15 | 15 | 4 / 8 / 3 | 0.0088 |
| Task D · L333 三臂 | 15 | 15 | 5 / 10 / 0 | 0.0723 |
| 最新 LLM-first · L333 六臂 | 30 | 30 | 34 / 40 / 1 | 0.0845 |
| 历史 Stagewise · L525 | 15 | 15 | 8 / 7 / 0 | 0.0093 |
| Scientific Stagewise · L525 | 10 | 0 | 缺同状态 bank 及双臂批次 | — |
| Numerical V4 · L333 | 25 | 25 | 19 / 26 / 5 | 0.0468 |
| Numerical V4 · L813 IVR 起点 | 15 | 10 | 1 / 4 / 0 | 0.0058（限可评分臂） |
| Numerical V4 · L813 Core-set 起点 | 10 | 0 | 缺同状态 bank | — |

Scientific Stagewise 的 2357 补跑已纳入真实收益和条件差值。135 行中有 110 行具备完整 Current-U gain，98 行具备绝对起始风险及相对减量。历史 L525 的 12 行缺少起始风险，状态内排序仍可复核。V4 L813 的 FL 批次有真实重训与实际 B32，其同状态完整 gain 缺本地工件。更晚轮次发生策略分叉，代理与重训结果属于各自状态的轨迹证据。

[逐状态批次、代理、真实及端点收益](../results/common_state_retrains.csv) · [逐 seed Spearman/Kendall 与最优差](../results/common_state_ranks.csv) · [方法对](../results/common_state_method_pairs.csv) · [严格条件差值](../results/common_state_conditions.csv) · [共同状态图](../figures/common_state_proxy.pdf)

## 计算及口径

已按原始尺度标准化的两端点 Jacobian 每行形成一个块。令 C=(I+J_LᵀJ_L)⁻¹，M_T=J_TᵀJ_T/(2|T|)。真实 B32 的 64 行 Jacobian 为 B，批后协方差 C_B=C−CBᵀ(I+BCBᵀ)⁻¹BC。完整 gain 为 tr(M_T(C−C_B))，相对风险减量用该值除以 tr(M_TC)，表示代理下被购买的方差份额。初始风险随 checkpoint、有效精度和梯度尺度变化。联合降幅涵盖批内冗余与互补。

Task C 使用正式 CUDA 资格回执。Task D 和六臂使用绑定原起点的正式 gain。历史 Stagewise 使用同历史 L525 的批次重评分。V4 L333 两个 IVR 臂核对发布的 CUDA 风险轨迹，其余三臂使用同 checkpoint CPU CountSketch-512 近似。原 CPU bank 对已封存 B32 的最终风险相对误差为 1.22×10⁻⁶ 至 4.10×10⁻⁵，逐 seed 回执另保留 CPU 重贪婪和原 CUDA B32 的差异。V4 L813 两个 IVR 臂使用原 CUDA 初始风险与同状态交叉参考风险。科学 B32 按 L/U 全域的既有编码恢复，A 取原 IVR，B 取科学选择顺序，C 取数值优先替换回执，D/E/F 取原 B 的槽位编辑，并用 CPU bank 对恢复批次逐一复算近似 gain。逐样本可用的 30 个比较条目另有固定开发区域误差。并列采用原排序容差 rtol=1e-8 和 atol=1e-10。最优代理并列时取其中较大的真实收益，所得代理最优差为保守估计。

[代码](../scripts/common_state_proxy.py) · [数值对照测试](../tests/test_proxy_woodbury.py) · [耗时及访问记录](../results/common_state_compute.json) · [V4 原始输出](../../../studies/active_learning/numerical_al_v4_method_improvement_20261202/results/round_outputs.tar.gz) · [历史共同状态](../../llm_numerical_revision_stagewise_20261206/MECHANISM.md)

## 典型反向与同向案例

- **实际验证。** Task D seed 6101 的 IVR A、融合 C、Scientific PureLLM B 的 CUDA gain 为 7.940899、7.836861、6.029945，真实 NRMSE 改善为 −0.018736、0.070841、0.272420。C 的严格 PE/EA 差值 MAE 较低，B 的全局误差较低。B 相对 C 的归一化 SSE 增益中，PE/EA 5/1 和 10/1 合计 94.6%，而 50/1 净恶化。收益归属单位是整批。
- **实际验证。** 历史 Stagewise seed 157 的 IVR gain 为 0.38275，真实收益 −0.00082。Random gain 为 0.14153，真实收益 0.02288。历史 887 与 12203 的代理赢家同时是真实赢家。
- **部分支持。** V4 L333 的五个起点将积分目标从 Current-U 改成固定 DEV，所有代理赢家维持原选择，4/5 seed 的代理与真实 Spearman 相同，12203 从 −0.158 到 +0.158。五个代理赢家均与真实赢家分离。在 Task D 6101 的两种目标下，A 均排在 B 前。对这些早期状态，目标参考差异不足以解释主要反转。Fixed-U0 的后期结果提示参考目标影响随候选池耗竭变化，固定 U0 与固定 DEV 两种证据分别解读。
- **证据不足。** L333、历史 L525 和 V4 L813 的方法板、候选库和前缀不同。当前缺少足够的同预算双来源重复，无法确认代理是否随模型状态改善。两个 L525 来源的残差条件化比较各只有一个实际批次。

[线性化及 DEV 目标对照](LINEARIZATION_AUDIT.md) · [固定参考机制](../../../studies/active_learning/numerical_al_v4_method_improvement_20261202/FIXED_REFERENCE_IVR_MECHANISM.md) · [6101 与历史 157 逐样本机制](../../llm_numerical_revision_stagewise_20261206/MECHANISM.md)
