# C：模型错设与已揭示批次的误差传播

## C3 离线受控对照

对 V4 的每个共同 L333 起点保留 Current-U、Core-set、Latent-FL 和历史 PureLLM 回放各一批。排除五个与 Current-U 同批、同重训 checkpoint 的 Fixed-U0 重复项。保留的 20 个批次均核对源和结果 checkpoint、同 seed 共同初始状态与有序 B32 的唯一绑定。比较同一批已揭示标签的线性均值更新和原合同下的真实冷启动重训。

对行级预测或严格单轴条件差，令原残差 \(r=y-f_0\)、更新 \(\delta=f_1-f_0\)。原平方误差减去新平方误差为 \(2r\delta-\delta^2\)。第一项为残差方向一致性，第二项为更新幅度代价。两项在归档原 mL 坐标分别计算。在严格对分类时，将变化量绝对值不超过 0.001 mL 的方向计为近零，并将增益绝对值不超过 1e−8 mL² 计为平局。所列均值以实际条件对或已有区域为单位，保留原始连续增益。归档区域的 RMSE 差异重放误差均在 0.0001 mL 容差内。[原分析合同](../model_misspecification_scientific_al_20261207/phase1_proxy_reliability/LINEARIZATION_AUDIT.md) · [复算脚本](misspecification_audit.py)

| PE/EA 严格差值 | 线性一致项 − 幅度代价 = 净收益，mL² | 冷启动同口径，mL² | 线性改善 / 冷启动恶化 | 线性恶化 / 冷启动改善 |
| --- | ---: | ---: | ---: | ---: |
| V1，2,184 个条件对记录 | 9.67 − 43.17 = −33.50 | 18.81 − 13.72 = +5.09 | 199，9.1% | 731，33.5% |
| V2，2,184 个条件对记录 | 44.58 − 121.88 = −77.31 | 76.82 − 47.50 = +29.31 | 234，10.7% | 712，32.6% |

两种更新的平均一致项均为正，线性预报的幅度代价明显更大。对线性恶化记录单独看，V1/V2 分别有 515/1,598 和 463/1,537 条朝减小残差的方向移动却越过改善区间，其余记录的方向项非正。只缩小更新可以降低过冲，无法修正这些方向错配。两个端点的五个 seed 分别都出现更多“线性恶化、重训改善”的记录。区域均值有同样的证据，648 个端点×区域×批次记录中，该分歧出现 318 次，反向出现 31 次。区域覆盖 EA 分段、样品上样质量段和上样溶剂体积水平，同一开发行可进入多个分层统计。[图](results/misspecification/signed_pe_ea_risk.png) · [逐严格对](results/misspecification/strict_pairs.csv.gz) · [条件轴汇总](results/misspecification/pair_axis_endpoint_summary.csv) · [逐 seed 和批次汇总](results/misspecification/pair_seed_arm_summary.csv) · [区域明细](results/misspecification/regional_decomposition.csv)

样品量严格差值的效应较弱。每个端点均有 652 条归档记录，线性对 V1 平均给出 +0.00154 mL²，真实冷启动为 −0.00513 mL²，V2 分别为 +0.00163 与 +0.00528 mL²。PE/EA 改善不能替代上样量结果。流速不在模型输入中，56 个条件对×批次记录在真实冷启动的输出差更新均为 0，线性更新小于 0.000006 mL。上样溶剂及其体积每个端点仅有四条重复批次记录，判断跨状态收益的支持很小。[区域汇总](results/misspecification/regional_axis_endpoint_summary.csv) · [原模型可表达性分析](../model_misspecification_scientific_al_20261207/phase2_model_blind_spots/MODEL_BLIND_SPOT_REPORT.md)

## 对 C1、C2 与 C3 的含义

这组证据支持把误差传播的方向和幅度分别验证。局部线性条件化包含单位工作协方差与固定 Jacobian，实际完整训练同时改变状态、优化路径和早停，现有证据无法分离各项的因果贡献。目标风险系数 C2 需要已揭示反馈证实区域改善可以迁移，不能从本次开发区域结果回填选点。测量噪声需要独立重复观测，当前残差同时包含模型偏差，支持将 C1 表述为工作协方差。C3 保留本次为离线诊断。后续验证应在预先冻结的目标支持和独立 prequential 残差上建立有方向的传播预测，并与单独的信息收益、代表性和两者的组合各做真实配对。当前 R-IDeA 未完成移植或在线验证。[V5 文献与方法矩阵](LITERATURE_AND_METHOD_MATRIX.md) · [V4 后验资格](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/POSTERIOR_QUALIFICATION.md)

全部评价使用当年已有的 416 行早停开发支持和历史已揭示批次。五个 seed 的划分可能重叠，来自同一状态的多批共享开发行，严格差值可以共享同一端，分布图和分歧次数只能作为描述统计。诊断目录含开发观测，独立于在线采集器且不供其读取。此次仅 CPU 复算，未新增任何标签揭示、模型拟合、API 调用或封存测试标签访问。[工件与校验](results/misspecification/run_receipt.json)
