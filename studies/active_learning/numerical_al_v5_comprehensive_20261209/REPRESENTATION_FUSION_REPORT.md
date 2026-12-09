# D · Chemical–Latent Fusion

## 数学和数据核验

V4 生产几何先计算两种距离。在同一有序当前 L 后接 U 上，latent 为 128 维平方欧氏距离，化学由半径 2 的 Morgan 2048 Tanimoto、六项 RDKit 理化描述符和实验条件三个等权块组成，各块分别以配对均值标准化。连续描述符和条件的每个坐标按当前 L 的标准差缩放。条件块将体积分数 EA、原样品体积和上样溶剂体积的平方距离，与离散上样溶剂不一致性等权。内部混合为 \(\alpha D_h/\overline D_h+(1-\alpha)D_c/\overline D_c\)，均值含对角线。\(\alpha=1\) 与 \(0\) 走原生比例和 at-tie 规则。统一保持当前 pool 顺序，Core-set 最大化最邻近已有中心的距离，Facility 则最小化当前 U 对中心的平均距离。V4 的均匀固定 U0 FL 和当前 U FL 对已入 L 的行给出零边际贡献，按共同顺序计分后的有序 B32 完全相同。 [V4 公式与等价证明](../numerical_al_v4_method_improvement_20261202/METHOD_DEFINITIONS.md) · [原生产几何](../numerical_al_v4_method_improvement_20261202/fusion.py) · [V5 分臂](representation_fusion.py)

这份化学几何优先表示结构、配方和操作分布。它使用体积而 QGeoGNN 条件轴使用密度乘体积，且稀有的溶剂类别通过除以总体不一致均值会得到更大的单个失配距离。化学几何也不包含完整的载量和流速表征或可学习度。提高化学覆盖可提供新探索信息，但工艺可表达性、成对效益及实际 NRMSE 仍需重训。V5 本轮保持原权重以隔离表示融合与目标变化，未加新可调权重。

## 离线证据

在五 seed 的 Current-U IVR 和 Core-set 自有 L333、L525、L813、L1005、L1229 共 50 个冻结状态，按原源码提取两种目标及五个 alpha 的 500 个合规有序 B32。五个共同 L333 的十个网格选批独立从原 checkpoint 所绑定的有序 latent、L/U 重新执行，全部复现有序 ID。历史绑定显示 Pure Latent Core-set 与早期 V3 的原 B32 相同。表中两种覆盖栏为相对该目标自己的纯 latent 变体，当前 U 到已测及新 B32 的平均距离减量之差。在每个冻结状态内用该状态选前的平均距离作比率分母，然后取所有状态的中位数。 [全 500 行](results/archive_ensemble_fusion/fusion_grid.csv) · [50 批精确复放](results/archive_ensemble_fusion/fusion_l333_replay.csv) · [工件散列](results/archive_ensemble_fusion/receipt.json)

| 采集目标 | α | 与纯 latent B32 重合 | 化学平均覆盖增量，百分点 | latent 平均覆盖增量，百分点 | 新分子中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Core-set | 0.00 | 0.5 | +11.10 | −10.03 | 4 |
| Core-set | 0.25 | 3 | +6.85 | −7.10 | 2 |
| Core-set | 0.50 | 4 | +4.73 | −5.54 | 1.5 |
| Core-set | 0.75 | 5 | +3.62 | −3.40 | 1 |
| Core-set | 1.00 | 32 | 0 | 0 | 1 |
| Facility | 0.00 | 0 | +17.93 | −15.91 | 5 |
| Facility | 0.25 | 1 | +14.82 | −14.37 | 5 |
| Facility | 0.50 | 2 | +11.89 | −11.22 | 4.5 |
| Facility | 0.75 | 3 | +8.48 | −8.16 | 4 |
| Facility | 1.00 | 32 | 0 | 0 | 2 |

Core-set alpha 0.75 在 44/50 个状态提高化学覆盖，而低支持样本的旧定义 p95 占比中位数从纯 latent Core-set 的 100% 降至 43.75%，alpha 0.50 则为 31.25%。严格 PE/EA 配对中位数从 39 降至 30 和 26，未见常见样品体积严格对增量。用同状态的嵌套委员会 K3 估计 L333 高不确定性，alpha 0.75 / 0.50 Core-set 的高四分位入选数中位数是 29 / 25，纯 latent 是 27；同样的 Facility 三组分别是 18 / 17 / 24。该 QBC 源仅为嵌套诊断的 L333 合法公开预测信号，晚期不同 L/U 没有共享同一个委员会。离线表还保留条件水平数、批内和对已有标签的严格对总数以及选择时间。 [原 V4 条件对](../numerical_al_v4_method_improvement_20261202/diagnostics/frozen_pairs.csv) · [覆盖权衡图](results/archive_ensemble_fusion/committee_fusion_archive.png)

五个共同 L333 另从同一归档 member 0 对完整 U2997 仅做 CPU 推理，推理工件的 scrubbed graphs 与原合同 SHA 一致。以当前 U 的各端点 q50 最高四分位定义高预测区。Core-set 的 α=1、0.75、0.50 入选中位数依次为 V1 25、24、22，V2 27、26、24。Facility 三组依次为 V1 24、17、14，V2 25、18、15。说明加入化学距离后，两个目标都相对减少高预测行，且平均覆盖目标的变化更大。五 seed 推理 9.10 秒，读取公开 U 特征和预测器权重，开发及测试标签读取为零。[高预测区逐 B32](results/archive_ensemble_fusion/fusion_l333_prediction_profile.csv) · [推理合规与散列](results/archive_ensemble_fusion/prediction_profile_receipt.json)

共享几何后，L813 中位 selector 时间约为纯 Latent Core-set 0.038 秒、alpha 0.50/0.75 Core-set 0.078 秒、纯 Latent FL 0.682 秒、Fusion FL 0.673 秒。单独生产融合还需承担两个距离矩阵构造和凸组合 I/O。3330 行 float64 的每个全距阵约 88.7 MB（十进制），因此原 geometry 及一次混合通常需要约 266 MB 峰值基础存储。历史轨迹的纯 FL A/B 未过已冻结 V4 门槛。该负证据约束平均覆盖目标的效能，不能直接替代 Fusion Core-set 的真实测试。

## 轨迹范围与状态

D2 两条新的 Fusion Core-set 分别以 0.75 和 0.50 从共同 L333 到 L1005，原计划总计 210 次主拟合；纯 Latent Core-set 优先复用符合设备资格的 V3 五 seed。D3 先复用合格的 V4 纯 Latent FL 与 D2 已经完成的重合预算，alpha 0.75 Fusion FL 的新增主拟合上限为 30 次。当前已完成的是 V4 归档的纯 FL 比较、V5 的全池几何复算和生产路由检查。任何新 V5 轨迹结果以同设备实际封存的选点、揭示、完整训练和验证回执计量。后期分叉与长程扩展需要相应预算和 D3 的真实预测或成本证据。 [连续运行入口](run_ensemble_fusion.py) · [V4 实际结果](../numerical_al_v4_method_improvement_20261202/RESULTS.md)
