# 按真实残差条件化的线性化审计

**实际验证。** 在七个不同、已封存的 checkpoint 上，复用了 30 条真实 B32 及其完整重训评价，对应 24 条不同的起点、批次与重训组合。Numerical V4 的 25 条 L333 记录含五对同批的 Current-U 与 Fixed-U0。去掉五个重复条目后，20 个 seed×批次中，冻结线性更新的开发 NRMSE 全部高于起点，完整重训在 15/20 次改善。冻结线性更新对完整重训的逐行预测差异在 20/20 次高于零更新。另完成 Task D seed 6101 的同起点三臂，其中 A 复用 V4 原 IVR 批次与 checkpoint；seed 157 两个不同来源的 L525 各有一个实际 B32。新增模型拟合、GPU、API、封存测试标签读取均为零。

| 同一批次比较 | 原始 NRMSE | 冻结线性 NRMSE | 完整重训 NRMSE | 线性更新对重训差异 | 零更新对重训差异 |
|---|---:|---:|---:|---:|---:|
| V4 L333，去同批重复后的 20 条均值 | 0.7410 | 0.8944 | 0.6849 | 0.6304 | 0.4114 |
| Task D 6101，原 IVR A | 1.0123 | 1.1637 | 1.0310 | 0.7059 | 0.4703 |
| Task D 6101，原 Scientific PureLLM B | 1.0123 | 1.3255 | 0.7399 | 1.1211 | 0.6228 |
| Task D 6101，Numerical-first C | 1.0123 | 1.2080 | 0.9415 | 0.8669 | 0.4592 |
| L525 seed 157，历史 PureLLM 来源，IVR 选点 | 0.5047 | 0.5453 | 0.5056 | 0.2789 | 0.2871 |
| L525 seed 157，Current-U IVR 来源，IVR 选点 | 0.5032 | 0.4923 | 0.4848 | 0.1875 | 0.1781 |

更新差异为固定 L333 端点尺度下的双端点等权 RMSE。V4 L333 去重后，逐行更新方向一致性 V1 为 53.5%、V2 为 52.6%，逐行更新差异 RMSE 为 4.78、8.34 mL。L525 两状态的 V1/V2 更新方向一致性分别为 55.5%/53.1% 和 54.1%/53.4%。两个 L525 状态的初始 NRMSE 相近，真实重训更新幅度不同。历史来源的线性更新略胜零更新，IVR 来源的线性更新略输零更新。两状态的批次与前缀同时变化，现有分母无法分离这些效应。

[逐批指标](../results/linearization_summary.csv) · [逐开发行变化](../results/linearization_dev_updates.csv.gz) · [固定开发区域误差](../results/linearization_development_regions.csv) · [逐对物理响应](../results/linearization_strict_pairs.csv.gz) · [实际 B32 授权残差](../results/linearization_batch_residuals.csv) · [函数更新图](../figures/linearization_updates.pdf)

## 条件更新的数学定义

令 r=(y_B−fθ(x_B))/scale，y_B 来自同方案已完成的授权揭示。单位先验精度及单位噪声下，L 的局部后验参数协方差 C=(I+J_LᵀJ_L)⁻¹。条件化后的均值在 DEV 的标准化变化为 J_dev C J_Bᵀ (I+J_B C J_Bᵀ)⁻¹ r。计算对 64×64 创新协方差使用 Cholesky 解。冻结线性与完整重训在相同的 416 行开发支持评估。Current-U 与 DEV 的方差目标对照只替换参考矩。严格响应先在每个条件水平内对重复行求均值，再计算水平差值。固定开发区域使用 EA 体积分数分段、上样质量分段和上样溶剂体积水平。

V4 使用原归档 SHA 绑定的 B32 选前和开发拟合后预测。Task D 6101 使用原冻结模型的 CPU 选前候选预测及实际 B32 揭示回执。两个 L525 输入均核对选点、揭示和新 L/U 相互绑定。历史来源的 L/U 与 DEV Jacobian 从原 checkpoint 在 CPU 重建。IVR 来源复用归档 L/U CUDA bank 并在 CPU 补 DEV 和选前批次输出。所有 CPU 开发 q50 与归档 q50 的最大绝对偏差小于 0.00014 mL。若原 CUDA L/U bank 缺失，使用原 checkpoint 的 CPU CountSketch-512 重建。数值测试使用独立直接精度矩阵解，覆盖联合协方差降幅、真实残差条件化均值和批次排列不变性。

[复算入口](../scripts/linearization_pilot.py) · [CPU Jacobian 构建](../scripts/physical_dev_bank.py) · [逐批排序及目标比较](../results/linearization_batch_ranks.csv) · [耗时与文件哈希](../results/linearization_compute.json)

## 对 H1 和 H4 的判定

- **实际验证。** 当前 R0 假设下的冻结线性更新无法代替上述 L333 的真实重训。在 Task D 6101，固定 DEV 代理仍将 IVR A 排在 Scientific PureLLM B 前，残差条件均值亦低估 B 的真实收益。V4 L333 的五个 seed 在更换目标时均保持原代理最优；真实最优在每个 seed 都发生在另一臂。
- **部分支持。** V4 L333 去重后，冻结线性与完整重训的严格 PE/EA 响应更新绝对差 V1/V2 平均 4.28/7.11 mL。两个 L525 分支这项差异较小，真实更新量也较小。流速差值维持数值零量级，与流速缺席模型输入一致。
- **证据不足。** A 对 C 的偏差容纳局部近似、单位噪声与先验尺度、CountSketch 以及完整重训从固定初始化出发等机制。V3 同路径相邻状态的函数和核几何变化是独立线索。L813 已有真实 V4 共同 B32 及开发预测，本地缺绑定的同状态 512 维 L/U bank 或可重建权重。L1229 已有冻结选点和参考风险诊断，本地缺兼具同起点和同批完整重训输入的档案。
- **尚未运行。** 更新 B（从原 checkpoint 非线性 warm-start）及同数据重复训练。一个六次拟合的试点是在一个 L333 和两个 L525 来源上，各固定一个实际 B32，复用原 C；在每个状态各做一次加入 B32 的 warm-start 和一次等训练协议、不加标签的 warm-start。若目标优先区分完整拟合噪声，另预先固定同数据的完整重训重复次数和训练随机流。新增拟合前需授权。

V4 L333 可由仓库内的 V4 round_outputs.tar.gz，L333 frozen_inputs 与 cpu_jacobians 重建。完整命令另需原历史 Task B 与 Task D 的逐轮个案导出、本地 Task B packet 权重及候选预测，以及 V3 v3_resume_bundle.tar.gz 中的 IVR seed 157 round 06/07。脚本参数接受全部来源路径。使用 --early-only 时，先生成五个 L333 dev bank，再运行脚本的仓库 V4 部分。
