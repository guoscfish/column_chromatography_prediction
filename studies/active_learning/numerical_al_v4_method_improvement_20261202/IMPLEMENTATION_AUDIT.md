# 实现审计

本地基线为 `62aec75b1b37f0abf0b8c0e2ade9fd7b47552713`，本地 `origin/main` 跟踪引用一致。既有 PureLLM 工作树包含用户修改。V4 的源码、配置、诊断和报告位于单独目录。

| 环节 | 生产调用与核验 |
|---|---|
| 主模型 | `SequentialSeedContext.fit` 调用 `fit_from_same_initialization`。每次重建相同初始化，使用 Adam、LR 0.001、batch 2048、max 1000 epochs、patience 100、固定训练及 shuffle seed，选择最早的最小 validation NRMSE。端点尺度固定在各 seed 的初始 L333。 |
| 图与输出 | `models/qgeognn_v2.py` 的 forward 输出两个端点的 q10、q50、q90。表示入口为 `coverage.extract_representations`，校验 canonical 顺序。fit runner 对送入模型的数据图清零，然后注入合法状态对应的揭示标签。 |
| IVR | V3 `Trajectory.acquisition` → V2 `run_cuda.acquire` → `current_gradient_bank` → `gradients.extract_bank` → `posterior.gradient_ivr`。V4 原样调用提取器与后验，加入 canonical reference 索引、安全的复用键和交叉风险评估。V2 archive 的 ordered contract 比对用 `stable_hash`，V2 round receipt 的 L/U 字段用 `ids_hash`。V3 L/U 用其独立定义。 |
| 覆盖 | V3 Core-set 复用 `coverage.coreset_tp_select`。V3 Fixed Chemical 复用 `fixed_chemical_matrix` 和 `numerical_selectors.joint_coverage_select`。V4 FL 在同一矩阵上独立更新 nearest distances。 |
| 批与恢复 | `run_v4.py` 继承 V3 的 selection seal、reveal、checkpoint 校验和恢复流程。模型阶段的未封存 partial attempt 另存。完成收据绑定 GPU、配置、源码、checkpoint SHA-256、tensor-state 和 ordered sources。 |
| 历史状态 | Stage A 逐轮对照依据已封存数据。L813 由 Stage A 入场、原 V3 有序批次与 phase integrity 绑定；抽取分叉时重新验证 fit contract 和 validation support，再恢复历史已揭示样本。 |
| 数据访问 | `RestrictedLabelStore` 管理标签。数值 acquisition 获取当前 Jacobian、latent 或合法协变量。Residual-aware 仅接收当前 L 已获响应。报告仅评估开发 validation，原始 test 保持隔离。 |

同状态分叉沿用历史 `qgeognn_v2_same_state_branching` 和 CW/Hybrid 的 ordered state 与冻结 checkpoint 原则。V4 从各自拥有的 L813 起步，同一历史方法的相同 checkpoint、L/U 支持才构成严格初始对照。历史 CPU 短跑、RTX 3090 和原 A100 的学习曲线分别保存。

## 等权参考实现与证据复核

数学证明将每个 \(r\in U_0\cap L_t\) 的每一步覆盖改进精确化为零。对规范的 \(U_0=U_t\sqcup(U_0\cap L_t)\)，所有合法候选的边际收益均共同乘 \(|U_t|/|U_0|\)。这一关系适用于任意共同前缀。共同的 canonical 候选顺序使 argmax 归纳得到完整有序 B32。[证明和反例](METHOD_DEFINITIONS.md)

| 审计项 | 实现与归档证据 |
|---|---|
| 两个集合的行身份 | `_state_arrays` 验证有限表示、唯一 canonical 行与 L/U 不交。 `_reference_rows` 将 U0 的原始顺序映射到同一个 ordered [L,U] bank。冻结协议中的 U0 与 L/U 分解绑定到 seed 和当前状态。 |
| 零行与稳定排序 | `_uniform_facility` 先识别已标注位置，然后按 [L,U] 中的当前池位置稳定排序实际需要计算的参考行。 `_latent_distances` 把相同 latent 行对的距离显式置零，避免平方距离展开的有限精度残差。 `select_facility` 对同一候选顺序执行贪心及并列规则。 |
| 分母与输出顺序 | 实际参与打分的参考行数除以全部参考行数就是审计缩放因子。打分与贪心结束后才缩放点分数、trace 和平均成本。零距离按原参考位置恢复，距离分位数也按完整参考集合计算。 |
| 归档核验 | 已有的 50 状态回执同时记录有序 B32 完全一致、所有缩放后的 singleton 分数精确匹配以及生产实现 SHA-256。此次只核对归档与源码摘要。 |
| 生产范围 | Phase A/B 保留已经注册的等权 `facility_fixed`。额外的 FL-U 运行在同一目标下没有新增对照信息。特征、距离、行权或中心约束变体属于独立设计。 |

Gradient-IVR 的 `reference_positions` / `select_gradient_ivr` 从共同 Jacobian bank 构造目标二阶矩。已标注的 U0 行可以继续进入固定目标矩，且其方差减量随候选改变。FL 实现中的零行剪除规则不能移用到该目标。[有限精度与等价性回执](diagnostics/facility_equivalence.json)
