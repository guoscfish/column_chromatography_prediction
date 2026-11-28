# Random L525、L813、L1005 冻结后验诊断

五个预登记 seed 的三个正式 Random CUDA 状态共 15 个均已完成 CPU 诊断。每个状态与 checkpoint 字节及参数哈希、有序 L/U、固定 L333 端点尺度、数据和代码版本绑定。当前 U 一直是等权参考总体，测试真值和当前 U 未揭示真值的访问次数均为零。下文所有 B32 都是候选身份和采集目标的冻结重放，未揭示这些候选的标签。 [逐状态绑定和标签审计](late_posteriors/state_provenance.json)

## 采集代理和数值稳定性

| 历史预算 | 正式尺度 Gradient-IVR 初始风险 | 正式尺度 Gradient-IVR 代理风险降幅 | RMS Gradient-IVR 降幅 | latent BLR 降幅 | 正式尺度 Gradient 经验有效秩 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 525 | 3.66519 | 52.18% | 21.94% | 14.39% | 152.1 |
| 813 | 0.97159 | 41.67% | 17.42% | 10.56% | 208.6 |
| 1005 | 0.62606 | 36.51% | 15.44% | 8.53% | 241.2 |

数值为每预算五 seed 均值。Gradient-IVR 正式式样按 L333 端点标准差缩放梯度，使用 512 维共享 CountSketch、单位先验精度和单位观测噪声。RMS 敏感性使用当前 U 的梯度能量再缩放。BLR 使用当前 L 的 latent 质心和行 RMS、每端点单独截距及单位精度先验。每列降幅均以该行该后验自身的初始风险为分母，真实重训效能由独立顺序窗口评价。BLR 的共轭求解只使用该历史 Random 状态中已经获取的 L 标签。

- 正式尺度 15 个联合协方差因子的数值秩均为 512，有效秩范围 94.1–272.6。正谱条件数为 (3.79	imes10^2) 至 (2.36	imes10^4)。
- 对全部 105 个梯度和 45 个 BLR 场景，2×2 预测边际与条件参数协方差的最小特征值分别至少为 0.2504 和 0.001207。Woodbury 结果与 Cholesky 直接重算的最大元素差为 (5.01	imes10^{-14})。
- RMS 单位噪声方案与正式尺度相交 8–18 个 B32 行。其余五个预冻结噪声和先验方案相交 7–20 行。两对只相差全局比例的先验／噪声设定，各自 480 个有序位置完全一致。结果表明近似排序对尺度假设敏感。 [完整谱与敏感性](late_posteriors/risk.csv) · [4,800 个选点及风险更新](late_posteriors/selected.csv)

![冻结后验的各自代理风险下降与重复使用的验证集覆盖](late_posteriors/late_posteriors.png)

## 开发集概率证据

同一 416 行验证集参与了历史 QGeoGNN checkpoint 的选择。以 canonical SMILES 分组的五折只用于后续方差对照和条件残差检验。冻结 BLR 编码器曾在完整历史 L 上监督训练。三种后验的概率结果均保留探索资格。

- 批量均值的中心 80% 区间在六个预算／端点组合上的覆盖范围，正式尺度 Gradient 为 98.70%–99.28%，RMS 为 95.00%–97.40%，BLR 为 94.52%–97.07%。默认单位噪声设定明显偏宽。
- 在预测绝对大小的分组交叉验证对照上加入正式梯度方差，V1/V2 的平均边际 NLL 分别降低 0.2372 和 0.1726。仅用其他四组折可见的验证残差条件化，正式梯度后验的平均联合 NLL 在 L525/L813/L1005 分别降低 0.3057、0.1009 和 0.0552。BLR 分别降低 0.0198、0.0048 和 0.0043。该诊断的残差来源仍是原 checkpoint 选择所用的验证集。
- 这些结果没有分辨真实测量噪声、模型偏差与未学习信号，亦未提供独立预测效能证据。此处的 CPU 核心统计覆盖全网梯度和 latent BLR。同状态真实 K=3 的 QBC、IVR 与 Gaussian EPIG 结果在下节和扩展报告中给出。 [边际概率](late_posteriors/development_marginal.csv) · [分组方差对照](late_posteriors/development_folds.csv) · [条件联合 NLL](late_posteriors/development_folds_joint.csv)

## 复现与成本

使用包含完整 `gradient_sketch` 的 CPU 捕获，分别由 `capture_frozen --round 6 --round 15 --round 21 --gradient-mode full-sketch` 生成。诊断在这些捕获上额外计算验证行的梯度和表示，全部处理累计 372.85 CPU 墙钟秒，并执行 45 次 BLR 共轭求解。没有新增 QGeoGNN 拟合、CUDA 内核或标签揭示。代码、设计和导出文件哈希见 [集合回执](late_posteriors/receipt.json)。

```bash
python -m studies.active_learning.numerical_al_v2_20261127.diagnose_late_posteriors \
  --anchor-root /path/to/random-checkpoints \
  --capture-root /path/to/full-sketch-captures \
  --output /path/to/late-posteriors
```

同一输出目录保留 SHA 绑定的 `states` 临时缓存，可断点续算。可用 `--ensemble-root` 补充同状态成员包，既有核心结果通过原缓存复用。

## 同状态 EMCM-MSE 补充检查

可用成员包时，独立入口验证相同 checkpoint、历史 L/U 和每位成员预测的 SHA，并核对 CPU 与 A100 对主模型 q50 的两端点推理。随后用完整 CPU 原始 512 维梯度库与真实 K3 的联合 q50 伪标签计算 EMCM-MSE。输出全池排序、与同后验 QBC／IVR 的排序关系、与正式尺度 Gradient-IVR 的 B32 交集、选中方向向量和冗余统计。入口只读取特征、索引和预测，并保留既有核心后验回执。

```bash
python -m studies.active_learning.numerical_al_v2_20261127.diagnose_late_emcm \
  --capture-root /path/to/full-sketch-captures \
  --ensemble-root /path/to/matched-k3-captures \
  --output /path/to/late-emcm
```

## L813 的 Stage B 成员复算

五个 L813 状态均已用封存的 Stage B Hybrid 成员完成补充诊断。当前 U 使用实际 A100 预测，验证使用同权重的 CPU 推理。五 seed 的同后验 B32 代理风险降幅为 Ensemble-IVR 95.54%、EMCM-MSE 94.71%、实际 Hybrid 批次 91.20%。EMCM-MSE 与 QBC 的单点秩相关为 0.900。名义中央 80% 区间的 V1/V2 覆盖为 96.44%/97.26%。本次无新拟合、无候选揭示或测试真值读取。L525/L1005 已使用真实 A100 成员另行完成后验和 EMCM-MSE 诊断。 [来源和计算回执](receipts/a100_stage_b/l813_pool_replay/receipt.json) · [同后验风险](receipts/a100_stage_b/l813_pool_replay/same_posterior_batch_risk.csv) · [复现入口](replay_stage_b_l813_pool.py)

全部 15 个较晚状态均有同状态真实 K3。L525/L1005 使用本轮封存的 A100 成员包，L813 使用 Stage B 的 A100 候选预测和 CPU 验证推理。[扩展报告](NESTED_A100_DIAGNOSTICS.md)
