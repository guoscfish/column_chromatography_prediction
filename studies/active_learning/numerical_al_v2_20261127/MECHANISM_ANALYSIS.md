# 同状态 PureLLM 批次机制

从 2026 年 11 月 27 日的已发布 PureLLM 导出中，抽取五个 seed 第一批已冻结并完成 CUDA 重训的选择。每个 seed 的 PureLLM、Random、Hybrid 和 CW-LCMD 共用 L333 初始化状态。对每批核对已有证据中的 split SHA、L/U ID、checkpoint bytes/state、选点顺序 hash 与 L365 验证收据。其他预算各轨迹的 L/U 和 checkpoint 不同，本分析仅涵盖 L333 的 20 批。分析在现有 CUDA 权重上离线用 CPU 提取模型信号，无新增标签、模型拟合或付费调用。
[原始 PureLLM 导出](https://github.com/guoscfish/column_chromatography_prediction/tree/c63ef50bde4da2ce44aaa36b2e3d68052f3b7577/reports/purellm_a7_stage_20261126) · [独立批次与状态绑定](purellm_l333/same_state_batches.csv)

## 选点时的代理与选点后的表现

所有代理在本 seed 共同的 L333 模型状态上计算。QBC 为标准化 q50 的 K3 经验分歧。化学距离等权混合 Morgan/Tanimoto、有限理化描述符、PE/EA 和上样条件距离。latent 使用共同主模型 128 维表示。覆盖改善为把批次加为中心后固定 U 参考的平均最邻距离降低比例。Ensemble-IVR 按两端点联合作为一个观测块，以固定 U 风险为参考，独立同方差的单位噪声只是代理设计。

| 首批方法 | 不同分子（均值） | 新分子（均值） | 平均 QBC 池分位 | 固定化学覆盖改善 | latent 覆盖改善 | Ensemble-IVR 风险降幅 | L365 验证 NRMSE 改善 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random32 | 30.2 | 5.2 | 50.7% | 7.03% | 7.21% | 56.65% | 0.0170 |
| Hybrid32 | 26.2 | 5.0 | 92.2% | 7.73% | 24.89% | 90.06% | 0.0339 |
| CW-LCMD32 | 28.6 | 6.8 | 89.3% | 8.56% | 17.11% | 89.48% | 0.0431 |
| PureLLM | 31.8 | 18.8 | 83.9% | 17.55% | 16.56% | 86.11% | 0.0774 |

同一 seed 内按四臂做排序，代理值与已观察到的验证增益的 Spearman 取五 seed 中位数。固定化学覆盖为 0.8，latent 覆盖及 Ensemble-IVR 均为 0.4，QBC、主模型预测大小、Gradient-IVR 和 EMCM 均为 0.0。这里每个关联只有四个批次，五个 seed 的分割也有重叠。固定化学覆盖是值得在后续同状态验证的候选信号，尚无证据可用于稳定地区分 LLM 自己的高收益和低收益批次。每个 seed 只有一批 PureLLM 且初始状态不同，不能用五个 PureLLM 的绝对代理数值跨状态排序。Hybrid 的 latent 和 K3 IVR 代理最优，PureLLM 短窗更好的验证增益也不足以证明其选择依据的单独因果效应。
[各 seed 关联](purellm_l333/within_state_signal_gain_associations.csv)

共享参数坐标的 q50 Gradient-IVR 在 L333 条件化后评分，用每 seed 固定 CountSketch-512、单位 prior precision、单位 observation noise，U 定义参考。同一后验下 PureLLM 风险降幅为 15.73%，Random 4.91%，Hybrid 18.58%，CW-LCMD 21.51%。EMCM-MSE 用合法 K3 q50 场景作为伪标签，均值梯度范数分别为 152.56、39.11、231.84、239.30。梯度范数以草图单位计，表中五 seed 平均只用于同一组配对的描述。Ensemble-IVR 和 Gradient-IVR 的相对降幅不互比，二者先验与秩不同。

## 严格单因素证据

按同一 canonical SMILES、CAS、柱规格、纯度和密度，以及其余四项条件完全固定，只把目标实验轴的不同水平计作对照。对新批次与历史 L、批内不同项目分别计数，读化学条件及 ID，不读候选真值。五个 seed 合计 PureLLM 对历史 L 有 68 个 EA 对、5 个上样体积对、2 个上样溶剂体积对，另有 1 个批内 EA 对。Hybrid 对历史 L 有 69 个 EA 对及 15 个批内 EA 对，CW 为 64 及 5；Random 含 21 个历史上样体积对及 1 个批内上样体积对。总对数受密集同分子系列影响，不等于独立例证数或策略质量。

模型在同一 L333 state 的合法 validation 上另以配对两水平的平均真值和平均预测求差。五 seed 合计有 546 个 EA、163 个样品体积、14 个流速、1 个加载溶剂体积及 1 个加载溶剂类型配对；重复出现在不同 seed 的同一个验证对不当成独立。各 seed 等权的 EA V1/V2 预测差分幅度比约 0.841/0.792，差分 MAE 3.08/6.04 mL。上样体积的幅度比约为 0.008/0.003。在真实差分至少为 0.1 mL 的配对中，EA 有 77.9%/82.1% 同向且预测差分也至少为 0.1 mL，上样体积仅为约 0.7%/0.0%。流速未编码，模型对严格只变流速的配对给出零响应。加载溶剂体积仅 1 对，不能辨识稳定方向。首批后局部响应未在承诺的配对模型上提取，故这些表说明共享起点的响应能力，不能把 L365 全局改善归因为某个局部因素。
[选点配对 CSV](purellm_l333/strict_one_factor_selected_geometry.csv) · [验证差分 CSV](purellm_l333/L333_validation_local_response.csv)

## 可复现范围

`audit_purellm.py` 读取冻结 commit 中的已接受选点和验证导出，读取 [CUDA 归档](historical_cuda/audit_receipt.json)核查的初始状态和本次捕获的、带 receipt 的数组。梯度程序只使用 q50 Jacobian、合法委员会伪标签和已经封存的批次，本次五个 seed、20 个批次均完成两种梯度代理的计算。详见[运行回执](purellm_l333/receipt.json)。数据支持未来优先比较化学覆盖、显式单因素覆盖和条件化风险是否提供相互独立的评价。未以这些历史关联筛选新方法或训练 LLM critic。


## 同卡 A100 短窗的选批与局部响应

五 seed 的 15 个 B32 中，Gradient-IVR 每批平均覆盖 29.4 个分子，其中 6.13 个此前未标注。Hybrid 分别为 26.7 和 4.93，Ensemble-IVR 为 13.3 和 3.33。两种 IVR 使用的风险代理不同，分子数和验证增益之间的关系仍需配对验证。

L429 上严格只变 EA 比例的验证对，Gradient-IVR 与 Hybrid 的 V1 差分 MAE 分别为 2.46 和 2.50 mL，V2 分别为 4.83 和 4.84 mL。两者对上样体积的预测幅度仍很弱。Gradient-IVR 的 V1/V2 平均差分幅度比分别为 0.012 和 0.007，Hybrid 为 0.018 和 0.009。五 seed 的主拟合加采集实测分别约为 5,329 秒和 1,302 秒，采集计时已经包含辅助拟合。[局部响应](receipts/a100_stage_a/full/local_response/validation_local_response.csv) · [选批几何](receipts/a100_stage_a/full/local_response/outgoing_batch_geometry.csv) · [逐轮成本](receipts/a100_stage_a/full/local_response/window_round_mechanisms.csv)
