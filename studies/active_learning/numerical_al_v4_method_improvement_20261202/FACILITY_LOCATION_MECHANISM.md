# Facility Location 的平均覆盖与远尾

在 Core-set 自有的 25 个历史状态中，两种 B32 使用相同有序 L/U、同一 checkpoint 和封存的 128 维 latent。诊断读取原先保存的选点与表示，未再次运行 Facility Location 或 Core-set。L333 使用共同 checkpoint；L525、L813、L1005、L1229 使用各 seed 的 Core-set checkpoint。下面的跨状态中位数用于描述机制，各预算的五个 seed 是配对单位。

## 平均改善来自候选质量分布的主体

将每个候选到最近已标注或本批所选中心的平方距离记为覆盖距离。下表先在每个状态计算选后 FL 相对 Core-set 的百分比差，再取 25 个状态的中位数。距离越低表示在同一 latent 中越接近已有中心。

| 当前 U 的选后距离统计量 | FL 相对 Core-set 的变化 | FL 距离更低的状态数 |
|---|---:|---:|
| 均值 | −8.00% | 25/25 |
| 中位数 | −9.93% | 25/25 |
| P90 | −9.09% | 25/25 |
| P95 | −4.18% | 24/25 |
| P99 | +5.73% | 3/25 |
| 最大值 | +65.07% | 0/25 |

L1229 五 seed 的选后平均距离中位数为 FL 3.33、Core-set 3.78，P95 为 28.85 和 33.32，P99 为 46.26 和 43.94，最大值为 74.26 和 46.52。在这五个状态中，FL 各自对应的最远残留点经过 B32 后仍保持原距 L 的距离。部分点所在区域的局部密度并不低，例如 seed 6101 的候选 `334348368030ba5ce3b6` 的 U 内 KNN 平均距离仅在第 24 百分位，却仍与 L 相距 74.26。这说明离已有中心远和在候选中孤立是不同现象。原始距离单位随 checkpoint 的 latent 尺度变化，跨预算的原始数值只描述各自状态。固定 U0 的分布包含被采集行的零距离，原始分位数同时受零值权重影响。[逐状态 U/U0 的选前选后分位数](diagnostics/facility_mechanism/coverage_profiles.csv) · [每状态远尾样本](diagnostics/facility_mechanism/tail_examples.csv)

## 局部密度与低支持区域

密度度量取候选到同一 U 内其它候选最近 10 个平方距离的平均值，值越小表示局部越密。稀疏和孤立以该量定义；低支持以到当前 L 的最近平方距离定义。各组的门槛都在当前状态的 U 上计算，等于门槛的点一并计入。

| 分组 | Core-set 选点数中位数 | FL 选点数中位数 | Core-set 平均距离降幅中位数 | FL 平均距离降幅中位数 |
|---|---:|---:|---:|---:|
| 密度最高四分之一 | 0 | 13 | 2.3% | 27.8% |
| 密度最低四分之一 | 8 | 4 | 37.0% | 31.4% |
| 最孤立 5% | 0 | 0 | 0.0% | 0.0% |
| 距 L 最远 5% | 32 | 15 | 72.2% | 57.0% |
| 距 L 最远 1% | 11 | 6 | 99.1% | 77.7% |

FL 给密集邻域分配更多中心，因为一次选点可以同时降低多行的覆盖距离。远角中部分候选的单点距离虽高，邻域可改善的参考质量相对较小。Core-set 的逐步最远点策略更常直接选到这类低支持行。两种策略的 B32 都会跳过部分候选空间中最孤立的点，候选孤立性自身不能解释谁能改善最大距离。[逐状态分组覆盖、选择比例与富集倍数](diagnostics/facility_mechanism/subgroups.csv)

## 分子、条件与高输出区域

两种 B32 的分子数中位数均为 28。FL 每批新分子中位数为 3，Core-set 为 1；所选分子在当前 U 中的候选行数中位数分别为 15 和 12.5。条件水平的覆盖较接近，两种方法的 EA fraction、上样体积和上样溶剂类型中位数分别为 7、3 和 2。上样溶剂体积为 FL 5、Core-set 6。严格 EA 单因素对主要来自与历史 L 的配对，FL 合计 557 对、Core-set 929 对，批内配对分别为 50 和 42。25 个状态的上样量、上样溶剂体积、上样溶剂类型及流速严格对均为零；相同分子和其它条件都固定的定义区分了这类证据与普通条件水平覆盖。[逐批分子与条件组成](diagnostics/facility_mechanism/batch_profiles.csv) · [逐状态严格单因素对](diagnostics/frozen_pairs.csv)

在原 25 个状态上，仅用封存 checkpoint 和清除标签的图在本机 CPU 得到候选 q50 和 q90−q10。高值组由各端点在同一 U 内的前 10% 定义。每列为 25 个状态的中位数。入选数量与邻域覆盖同时报告，避免把未直接选中解读成整片区域缺乏覆盖。

| 当前 U 中的高值组 | Core-set 选点数 | FL 选点数 | Core-set 组内平均距离降幅 | FL 组内平均距离降幅 |
|---|---:|---:|---:|---:|
| V1 q50 前 10% | 1 | 1 | 37.2% | 26.7% |
| V2 q50 前 10% | 1 | 0 | 30.6% | 0.0% |
| V1 q90−q10 前 10% | 2 | 1 | 36.0% | 23.8% |
| V2 q90−q10 前 10% | 2 | 1 | 47.1% | 45.7% |
| L333 共享 QBC 前 10%，五个状态 | 21 | 12 | 47.7% | 48.3% |

在这组状态中，高预测 V2 和高跨度 V1 是 FL 相对覆盖较弱的区域。L333 的高 QBC 组表现不同，FL 虽然直接选择得较少，组内平均覆盖改善与 Core-set 接近。q90−q10 是量化模型输出跨度的信号，最多有 1.30% 的 V1 行和 1.89% 的 V2 行发生端点交叉。只有共享 L333 有经过验证的同状态委员会，晚期高跨度的结论按代理信号解释。所有输出均属于采集前预测，不能据此判定高输出或高跨度候选的实际误差。[逐组覆盖与选择](diagnostics/facility_mechanism/subgroups.csv) · [候选预测秩和跨度交叉比例](diagnostics/facility_mechanism/batch_profiles.csv)

## 预测收益的验证

历史 Core-set 实际下一批的开发结果给出背景。25 个冻结起点中 12 个的下一轮 NRMSE 下降，选后减选前 NRMSE 中位数为 +0.0006。V1 RMSE 变化中位数为 +0.0096，V2 为 −0.0417。同样的 20 个有严格 EA 响应记录的历史转移中，EA 响应差的 MAE 变化中位数为 V1 +0.0402 ml、V2 −0.0866 ml。另有上样量 20 个可比状态，溶剂体积和类别各 4 个可比状态。这里记录的是 V3 Core-set 实际训练的开发结果。冻结的 FL 批次只提供选前机制证据。[历史端点变化](diagnostics/facility_mechanism/historical_validation_changes.csv) · [历史单因素响应变化](diagnostics/facility_mechanism/historical_response_changes.csv)

本次补充时 Phase A/B 完整配对尚未封存。完成后以 Phase A 的 L333–525 与 Phase B 的 Core-set 起点 L813–909 为两组主要对照，先核对两个策略的共同起始状态、同种子、同物理卡和完整开发轨迹。Phase B 的 IVR 起点则单列为 FL 与 Current-U IVR 的比较。按原合同评估开发 AULC、终点 NRMSE、V1/V2 RMSE 和严格单因素响应。另用每一轮实际 B32 计算对应 checkpoint 上的平均覆盖降幅，和同一轨迹下一轮观察到的 NRMSE 降幅相配。首轮为同状态比较，后续报告两条各自发展的配对学习路径。先在每个 seed 内汇总重复轮，然后报告五个 seed 中覆盖与预测都占优的数量，保留不同方向和亚组退化案例。该关联诊断补充已冻结的推进门槛，不改变门槛。[完整阶段校验](supplement_phase_review.py) · [完整阶段逐轮几何与收益关联](facility_outcome_linkage.py) · [截至本次的完整性核验](diagnostics/facility_mechanism/outcome_linkage_receipt.json)

## 复现和计算

以已封存、按原目录布局导出的 V3 工件运行。图缓存须先用既有流程清除标签。诊断包含 25 次候选池 CPU 前向推理，推理耗时合计 141.8 秒，本机总耗时 181.9 秒。等价 FL 版本、历史 Core-set、GPU 训练、原测试标签和付费 API 的计数均为零。[计算与摘要校验](diagnostics/facility_mechanism/receipt.json)

```bash
module=studies.active_learning.numerical_al_v4_method_improvement_20261202
python -m "$module.facility_mechanism" --v3 "$LOCAL_V3_STATES" --cache "$SCRUBBED_GRAPHS" \
  --capture "$SHARED_L333_COMMITTEE" --output "$DIAGNOSTIC_OUTPUT"
python -m "$module.facility_outcome_linkage" --run-snapshot "$LOCAL_V4_COMPLETE_RUN" \
  --analysis "$LOCAL_V4_COMPLETE_ANALYSIS" --output "$LINKAGE_OUTPUT"
```
