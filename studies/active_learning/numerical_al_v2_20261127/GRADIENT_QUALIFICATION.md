# 全网络梯度后验的冻结状态检查

五个正式 CUDA L333 checkpoint 已按文件摘要和 tensor-state 绑定。复用当时 L/U 的共享参数 CountSketch-512，在每个 checkpoint 上以 CPU 提取 416 个合法验证行的双 endpoint 梯度，共 2,080 行。均值来自原主模型 q50，梯度在每端点的 L333 σ 上标准化。验证标签曾用于 checkpoint 选择，以下为开发诊断。

实际 Stage A 梯度法直接使用标准化双输出梯度 `J/σ`，其先验精度为 I，独立观测误差为 I。历史 unit-noise 机制和本研究的 PureLLM 批次诊断在端点标准化后，再用 U 的平均梯度能量之平方根除整个 Jacobian。此改动保留特征方向，但在固定单位 prior/noise 下改变了模型信号方差、相对正则化和选样目标；相同单位的数值设置并不定义同一个概率模型。所有条件在最终表计算前固定，并保留所有 seed。

| 场景 | V1 / V2 的 80% 覆盖 | V1 / V2 边际 NLL | 双端点预测协方差均值 |
| --- | ---: | ---: | ---: |
| Stage A 实际规则，未加 U-RMS | 99.62% / 99.62% | 1.988 / 1.864 | 11.539 |
| U-RMS，单位 prior/noise | 95.19% / 95.43% | 1.204 / 1.181 | 0.057 |
| U-RMS，噪声 0.25 I | 87.93% / 88.70% | 1.102 / 1.060 | 0.033 |
| U-RMS，观测误差相关 0.5 | 95.19% / 95.53% | 1.204 / 1.181 | 0.566 |

V1/V2 标准化残差的样本协方差在五 seed 上均值 0.444，包含模型偏差及应用误差；相关噪声设定只是敏感性分析。Stage A 和 U-RMS 的单位噪声版本，两端点均无 seed 的覆盖落入 70%–90%。U-RMS 噪声 0.25 是预定的敏感性项，覆盖依然超出 pooled 75%–85% 门槛，且没有独立确认。完整先验精度、高噪声、谱及 95% 区间结果见输出表。

在按分子划分的五折开发验证中，用其他折的残差检查跨行条件预测。Stage A 的跨行条件化将较宽模型的边际 NLL 平均降低 0.544/0.494，却在两个端点各 5/5 seed 提高 RMSE，平均高出 0.187/0.137。U-RMS 条件化平均降低 RMSE 0.024/0.019 V1/V2，在 4/5 和 3/5 seed 胜过未条件化的点预测。原 Stage A latent variance 加入按预测大小估计的方差控制后，边际 NLL 改善 0.086/0.007，方向为 5/5 和 3/5 seed；独立验证前应将其当作开发假设。V1/V2 latent variance 和预测大小在此阶段的相近误差相关性不足以支持可靠概率校准。

结论为 **资格未通过**。Stage A 的矩阵正确性与代理目标仍可独立核对，这些检查未证明原始线性化风险的跨行预测有效性。需用无重复暴露的合法开发状态或端到端 cross-fitted encoder 区分测量噪声、模型误差和线性化误差。

[冻结配置](GRADIENT_QUALIFICATION_CONFIG.json) · [边际结果](frozen_results/gradient_qualification_marginal.csv) · [联合结果与谱](frozen_results/gradient_qualification_joint.csv) · [分组交叉诊断](frozen_results/gradient_qualification_development_folds.csv) · [联合交叉诊断](frozen_results/gradient_qualification_development_joint.csv) · [运行回执](frozen_results/gradient_qualification_receipt.json) · [复现入口](gradient_qualification.py)
