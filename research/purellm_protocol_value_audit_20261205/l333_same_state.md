# L333 同状态数值行为对照

五个共同 seed 上，新 PureLLM 首批都降低了 Gradient-IVR singleton 平均分位、全批 IVR 风险减量和 latent 平均覆盖增益。它同时增加了新分子数的五 seed 平均值，由 18.8 增至 21.0。化学平均覆盖降幅由 17.55% 变为 16.66%，变化小于 latent 平均覆盖降幅由 16.56% 到 8.42% 的变化。同一训练起点已经出现这类取舍。首批代理差异可以解释选点方向的变化，实际验证收益和硬件差异另见配对学习曲线。 [55 批指标](l333_metrics.csv) · [1,760 条选点记录](l333_selected_rows.csv) · [状态与来源哈希](l333_provenance.json)

## 五 seed 等权平均

分位按 seed 分别在完整 U 内计算并以百分数展示。风险降幅为完整 B32 降低的初始 IVR 风险比例。FL 增益是整个 U 的平均平方 latent 半径下降，表内保留 latent 原单位。化学降幅指 V3 复合化学距离的平均半径下降。任一高区包括 V1/V2 的高 q50 和高区间跨度四个集合的并集。

| 首批 | IVR singleton 分位 | QBC 分位 | IVR 风险降幅 | FL 增益 | 化学降幅 | 新分子 | 任一高区命中/32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PureLLM A7/M2 | 81.26 | 83.91 | 53.46% | 35.39 | 17.55% | 18.8 | 20.2 |
| PureLLM Astra/xhigh 重跑 | 59.02 | 66.77 | 40.61% | 18.95 | 16.66% | 21.0 | 12.2 |
| Gradient-IVR32 | 96.04 | 91.19 | 64.93% | 40.85 | 10.90% | 8.0 | 28.0 |
| Core-set32 | 89.02 | 88.18 | 57.14% | 51.04 | 7.40% | 4.2 | 28.2 |
| CW-LCMD | 93.69 | 89.28 | 61.40% | 35.80 | 8.56% | 6.8 | 28.4 |
| Hybrid | 90.03 | 92.20 | 57.63% | 51.92 | 7.73% | 5.0 | 28.8 |
| Fixed Chemical32 | 55.42 | 54.33 | 38.78% | 18.25 | 18.41% | 21.4 | 5.8 |
| Random | 51.76 | 50.74 | 36.03% | 14.37 | 7.03% | 5.2 | 6.4 |
| QBC32 | 83.48 | 99.48 | 32.29% | 17.25 | 4.78% | 3.4 | 26.2 |
| Latent FL | 86.83 | 81.36 | 55.37% | 63.34 | 10.17% | 7.4 | 23.2 |
| Fusion FL，latent 权重 0.75 | 79.62 | 74.68 | 51.91% | 52.35 | 17.65% | 10.0 | 15.8 |

Gradient-IVR32 用冻结首批作参照。旧版取得这个批次风险减量的 82.39%，新版取得 62.59%，比例先逐 seed 算后等权平均。QBC32 的分位最高，完整批次 IVR 减量仅为初始风险的 32.29%，且每批平均仅覆盖 11.4 个不同分子。这个例子说明单点信号和完整批次目标各反映一种行为。固定 U₀ 与当前 U 在 L333 完全相同，V4 封存的两种 IVR 参考在五 seed 均产生同一有序 B32。 [完整结果](l333_metrics.csv) · [V4 固定状态回放](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/FROZEN_STATE_DIAGNOSTICS.md)

## 逐 seed 配对

每格为旧版 → 新版。高区命中以数值候选行为计数。严格对照计数使用批对既有 L 的条件配对。

| Seed | IVR singleton 分位 | QBC 分位 | B32 IVR 风险降幅 | FL 增益 | 新分子 | 任一高区命中 | 严格 EA 对 | 严格上样量对 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 157 | 85.00 → 58.14 | 86.44 → 54.59 | 55.94% → 40.47% | 39.70 → 15.62 | 19 → 24 | 25 → 5 | 13 → 8 | 1 → 1 |
| 887 | 80.84 → 55.99 | 87.20 → 78.03 | 52.70% → 35.58% | 18.87 → 9.57 | 16 → 10 | 19 → 21 | 18 → 10 | 1 → 13 |
| 2357 | 80.58 → 62.72 | 85.16 → 70.36 | 53.92% → 43.81% | 38.79 → 25.32 | 21 → 18 | 19 → 10 | 10 → 12 | 1 → 2 |
| 6101 | 78.98 → 77.32 | 78.12 → 78.98 | 53.54% → 50.66% | 50.10 → 37.10 | 22 → 27 | 20 → 19 | 9 → 5 | 1 → 0 |
| 12203 | 80.90 → 40.93 | 82.65 → 51.89 | 51.21% → 32.52% | 29.49 → 7.12 | 16 → 26 | 18 → 6 | 18 → 2 | 1 → 4 |

- **覆盖尾部。** 旧版、新版的 latent P95 降幅分别为 20.90%、8.17%，P99 降幅为 29.24%、11.81%，最大半径降幅为 12.74%、0.00%。最大化学半径的降幅同序为 15.63%、26.58%。化学几何与模型 latent 对批次的排序可以不同。
- **高区。** 高 V1/V2 q50 命中均值分别由 14.6/17.2 降为 8.6/9.2，高 V1/V2 跨度命中由 14.4/14.8 降为 8.2/9.6。高区内平均 latent 半径降幅按这四组依次由 33.64/35.80/31.97/31.91% 降为 12.05/11.86/11.21/12.09%。887 是高区直接命中增加的例外，它的批次风险与高区 latent 覆盖仍下降。
- **严格条件对。** 批对 L 的 EA 对由每批 13.6 降到 7.4，参与至少一对的 B32 行由每批 12.0 降到 6.0。上样量对由 1.0 升到 4.0，新增主要来自 887 的 13 对，涉及 11 个选点。旧版批内有 1 个严格 EA 对，新版为 0。旧版有 2 个批对 L 的上样溶剂体积对，新版为 0。两版的上样溶剂类别对均为 0。新版另有 1 个批对 L 的流速对。
- **首批几乎重选。** 新旧 B32 在 157、887、2357、6101、12203 的交集依次为 1、1、3、1、1 个 ID。与冻结 IVR 的交集，旧版为 1、4、3、1、4，新版为 0、2、1、1、0。仅看交集会遗漏贡献接近的替代候选。 [选点逐行表](l333_selected_rows.csv) · [严格条件对与轴值](l333_strict_pairs.csv)

## 计算口径与来源

1. 每 seed 以 V3 Fixed Chemical32 的 L333 拟合回执及发布 SHA 为起点，核验 checkpoint 文件、tensor state 标识、有序 L333 与 U2997、128 维 latent 和端点标准差。新版 B32 由平台冻批和 selection 文件哈希绑定，B32 加入 L 后与新版 L365 的拟合范围哈希一致。旧版 B32 同时匹配 1dbbdee0a 的原始接受记录、V4 批次台账和 Phase D 冻批。Gradient-IVR32、Core-set32、CW-LCMD、Hybrid、Fixed Chemical32、Random 来自历史接受批次，QBC32 来自 V2 Stage A 轮次回执，两种 FL 来自 V4 L333 冻结诊断。 [输入打包清单](l333_frozen_inputs_manifest.json) · [V4 历史批次台账](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/behavior/accepted_batch_ids.csv) · [V4 Phase D 首批](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/PURELLM_PHASE_D_BATCHES.json)
2. Singleton 排名取历史 Gradient-IVR 分数文件，以平均名次处理并列。全批 IVR 用同一 checkpoint、L/U 顺序和 seed 的 V1/V2 尺度，在冻结的双输出 512 维 CountSketch 中计算。对同一个固定 U₀ 的风险，采用等权端点、单位先验精度和单位观测噪声。用完整 B32 更新精度矩阵，并由更新前后迹差计算减量。五份原始 CUDA Jacobian 文件未在可访问的本地归档中找到，远程只读核查超时。本轮用已封存权重和标签清零的图在 CPU 重建。与原 singleton 的相对 L2 误差为 0.038%–0.107%，保留历史 B32 后，复算最终风险相对误差为 0.00012%–0.00410%。CPU 重新贪心的 B32 集合与冻结 B32 相交 27–32 个，因此完整批次结果应标记为同状态 CPU 重建代理，实际历史 B32 始终按封存 ID 固定。 [状态与数值核验](l333_provenance.json) · [Jacobian 重建程序](ivr_rebuild_bank.py)
3. QBC 复用遗留 V2 的完整 K3 pool 表。三个成员的 checkpoint 哈希与 Stage A 的主模型及两个辅助成员相符，U 顺序和 V1/V2 尺度逐 seed 核验。用表内三个标准化 q50 重算双端点等权离散度，并以已封存 QBC 分数处理并列。V4 历史行为汇总中的旧版均值为 83.28%，本次固定委员会逐候选表的均值为 83.91%。两版此次共用后者的逐候选源。 [委员会逐候选表](../../studies/active_learning/numerical_al_v2_20261127/ensemble_diagnostics/pool_scores.csv) · [委员会归档回执](../../studies/active_learning/numerical_al_v2_20261127/ensemble_diagnostics/receipt.json)
4. 覆盖固定对整个 U 求到 L 或 L∪B 的最近距离。Latent 距离为冻结 128 维表示的平方欧氏距离，FL 是距离均值的绝对下降。化学距离沿用 V3 核，由 Tanimoto、描述符和条件距离组成，连续变量以 L333 拟合尺度。新分子是 L333 中未出现过的 canonical SMILES。严格对照固定分子、CAS、柱规格、纯度、密度及其他已记录工况，仅容许指定轴改变，任一固定上下文缺失的行排除。批内和批对 L 分别计数。V1/V2 高区用新版初始 checkpoint 的归档 U 预测，逐端点按全 U 的 q50 或绝对 q90–q10 的 P90 划分，阈值处并列保留。部分预测存在分位交叉，各 seed 的数量见来源表。 [风险阈值与交叉计数](l333_provenance.json) · [逐批覆盖和条件计数](l333_metrics.csv)

## 复现

[l333_frozen_inputs.tar.gz](l333_frozen_inputs.tar.gz) 包含五 seed 冻结 checkpoint、L/U 索引、latent、拟合回执和历史单点分数。压缩包 SHA-256 为 eec5292e631e075beaf50cfc830a73ddf89b0013a34b305d700192ac3be16a87。包成员与源哈希见输入清单。成员范围为 L333、U2997 和训练元数据，实际分析只解析特征、预测、状态索引与收据。运行过程未使用封存测试标签、额外模型训练或 LLM 请求。 [输入清单](l333_frozen_inputs_manifest.json) · [冻结输入加载](l333_common.py) · [全批评分程序](l333_compare.py)

从仓库根目录使用已安装 SciPy、RDKit、PyTorch 的项目环境运行。已有标签清零图缓存可通过 Jacobian 重建程序的 --graphs 参数指定。使用 --summary-without-banks 并给定独立的 --output 目录可单独复现覆盖、条件与历史单点分位。

~~~sh
audit=research/purellm_protocol_value_audit_20261205
inputs=$(mktemp -d /private/tmp/l333-audit-inputs.XXXXXX)
tar -xzf "$audit/l333_frozen_inputs.tar.gz" -C "$inputs"
PYTHONPATH=. python "$audit/ivr_rebuild_bank.py" --frozen "$inputs" --stage "$inputs"
python "$audit/l333_compare.py" --frozen-root "$inputs" --stage-scores-root "$inputs"
~~~
