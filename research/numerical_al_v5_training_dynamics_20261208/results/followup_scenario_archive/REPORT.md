# B2/B3 归档试验 · 分子留出风险与历史残差情景

五个自有 N0 L525 状态各有三个独立封存且真实冷启动重训的 B32，分别为 replay-best A0、Trajectory Kernel-IVR 和 Multi-checkpoint Marginal IVR。保留 seed 157 的描述性结果，预定推进判断使用 887、2357、6101、12203。每个状态只比较自己的三臂。归档菜单较窄，当前试验检验的是低成本数值代理能否在这些已经执行的批次中排对顺序。没有新 QGeoGNN 拟合。[事先登记的配置](config.json) · [封存评分](score_manifest.json) · [冷启动对照回执](evaluation_manifest.json)

## 情景与风险支持

每个 seed 将当前 525 行按 canonical SMILES 分五折。每折在其他四折拟合同一个预设结构与条件 ridge 模型，留出折作为风险支持。特征为 128 位 Morgan、六项分子描述符、样品条件和同结构的 EA 交互。标签尺度只由训练折的 L333 子集估计。候选只用公开特征，已揭示历史只使用当前 L 内 N0 的前六批。对每批残差重新执行滚动 ridge 预测，只有该历史时点之前、且未被整分子留出的训练折观测进入预测器。每折 138–168 条残差，V1/V2 相关 0.882–0.932。所用联合经验残差构造配对 V1/V2 情景，候选行间独立。由于风险是两端点分别计平方损失再求和，方法只通过协方差对角影响该目标，相关性保留用于诊断。原 QGeoGNN 历史全 L 拟合的预报不进入内层风险评估。

以训练折的岭解 \(\hat\beta\) 为中心，候选假设响应为 \(X_B\hat\beta+\epsilon_B\)。设传递矩阵 \(T=X_H P^{-1}X_B^\mathsf{T}(I+X_B P^{-1}X_B^\mathsf{T})^{-1}\)，其中 \(P=X_L^\mathsf{T}X_L+\Lambda\)。用捐赠残差的一、二阶矩直接对 \(2r_H(T\epsilon_B)-(T\epsilon_B)^2\) 积分，避免有限情景抽样导致排序抖动。每折每臂对一个共同随机残差样本核对更新后的直接拟合。保留同特征 IVR 与中心化残差作为机制对照。风险支持每折 91–124 行。当前 U 中约 90.0%–91.8% 的行属于当前 L 已有分子，内折有意考查跨分子风险，和 Row 部署分布存在差异。历史 B32 也经过 N0 的非随机选择，这些残差只视为工作情景。[评分代码](../../scenario_archive.py) · [特征和折分](../../online_teacher.py) · [逐折数据](per_fold.csv)

## 冻结后的真实验证

先运行评分入口、落盘校验清单，再由独立调用读取已经归档的最终标量 Combined NRMSE。未读取当前 U 真值、开发标签或封存测试标签，也未启动 LLM 或 GPU。相关系数均先按同一状态内三臂计算，再对 seed 取中位数。后悔值是所选臂和菜单中真实最佳臂的 NRMSE 差。

| 评分策略，独立 4 seed | 命中真实最佳 | Spearman | Kendall | 平均后悔值 |
| --- | ---: | ---: | ---: | ---: |
| 配对历史残差情景 | 1/4 | −0.750 | −0.667 | 0.011556 |
| 去均值残差灵敏度 | 0/4 | −0.500 | −0.333 | 0.021456 |
| 同特征 IVR | 1/4 | −0.500 | −0.333 | 0.019898 |
| 固定选 replay-best A0 | 2/4 | — | — | 0.007328 |

情景风险对全部 15 个反事实 B32 的估计均为负，归一化平方风险增益为 −0.11263 至 −0.01734。候选比较仍按原事先登记的相对排序。平均后悔值及相关未满足推进条件。这组负结果限定该轻量 ridge 更新、内层跨分子目标及三臂菜单的组合。有限步 QGeoGNN 或更接近当前 U 的独立目标仍需各自的同状态资格测试。两段 CPU 墙钟计时约 1.4 秒，不含 Python 启动。[排名图](scenario_reranking.png) · [逐 seed 后悔值](per_seed_regret.csv) · [配对分数及冷启动](score_vs_cold.csv) · [完整分母](cohort_summary.csv)

## 复现

从仓库根目录运行，目标目录只需要先复制本次 `config.json`。

```bash
output=$(mktemp -d)
cp research/numerical_al_v5_training_dynamics_20261208/results/followup_scenario_archive/config.json "$output/"
OPENBLAS_NUM_THREADS=2 python -m research.numerical_al_v5_training_dynamics_20261208.scenario_archive score "$output"
OPENBLAS_NUM_THREADS=2 python -m research.numerical_al_v5_training_dynamics_20261208.scenario_archive evaluate "$output"
```
