# Layer-wise IVR 冻结状态诊断

Seed 157 在公共 L333/U2997 和 Current-U IVR 自有 N0 L525/U2805 上完成全池筛选，并在相同 16 个 L 行与 64 个 U 行上先进行了小池资格检查。两份源 checkpoint 的文件散列逐一匹配 EIT 42030 当前 N0 台账。两次实验实际读取标签 0 个、新拟合 0 次。这里的 L333→L525 对比跨越独立训练的主动学习轮次，单次拟合内部的训练阶段漂移由 Trajectory-IVR 实验估计。[全池回执](results/layerwise_full/receipt.json) · [小池回执](results/layerwise_subpool/receipt.json) · [N0 逐轮台账](../scientific_active_learning_agent_20261207/results/n0_h2_l653_42030/per_round.csv)

## 表示与选点

真实参数分组来自 `QGeoGNNV2` 注册模块。预测层取 `head` 全部参数，图骨干取 `backbone`，条件组取 `condition_branch`。V1/V2 的 q50 先由同一个共享参数 CountSketch 投影，按原 L333 总体标准差统一端点单位，再将模块联合核平均对角元缩放至全网络原值。每个模块都用相同 L、U、单位观测协方差、等权双端点风险和 B32 贪心。独立取模块参数的导数与全网梯度切片核查通过。把三组未缩放 sketch 直接相加可重构全网 sketch，两个全池状态的相对误差小于 \(5.0\times10^{-8}\)。独立 CPU 全网 B32 与 E 的 A0 在两个状态都有序一致，L525 也与 EIT 归档的 B32 逐行有序一致。[模型](../../src/qgeognn_al/models/qgeognn_v2.py) · [诊断入口](layerwise_audit.py) · [资格回执](results/layerwise_full/qualification.json)

| 参数组 | 参数量 | 有效秩 L333 / L525 | Singleton Spearman 对全网 L333 / L525 | 与全网 B32 重合 L333 / L525 | 在全网 IVR 目标上达到原贪心减量 L333 / L525 | 16 行独立 CPU 提取 L333 / L525 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全网 | 458,952 | 29.87 / 23.99 | 1.000 / 1.000 | 32 / 32 | 100.0% / 100.0% | 0.145 / 0.134 秒 |
| 预测层 | 774 | 4.81 / 4.88 | 0.688 / 0.427 | 5 / 6 | 86.7% / 75.4% | 0.024 / 0.022 秒 |
| 图骨干 | 455,846 | 29.88 / 23.97 | 0.984 / 1.000 | 7 / 12 | 100.34% / 99.82% | 0.149 / 0.130 秒 |
| 条件模块 | 2,332 | 2.49 / 2.98 | −0.096 / −0.042 | 1 / 0 | 57.5% / 32.0% | 0.028 / 0.023 秒 |

小池的骨干与全网重合均为 32/32，但全池上同状态中心化核对齐仍超过 0.9998 时，重合降至 7/32 和 12/32。用原目标重放，骨干与全网的风险减量仍近似相同。这说明在本状态上，对核做很小扰动即可改变许多贪心候选，同时几乎不改变完整批次价值。单有小池重合率或高核对齐不足以预测全池 B32。预测层和条件模块独立提取耗时约为全网的六分之一和五分之一，但代价包括低有效秩和全网代理目标下降。全池两状态共 88.74 CPU 秒，两次联合提取耗时 29.80 和 32.21 秒，四组投影共享一次全网梯度提取。模块独立计时为同一 16 行、两次测量的中位数，全池端到端加速未经单模块运行验证。[L333 单点分数](results/layerwise_full/L333_singleton.csv) · [L525 单点分数](results/layerwise_full/L525_singleton.csv) · [L333 B32](results/layerwise_full/L333_B32.csv) · [L525 B32](results/layerwise_full/L525_B32.csv)

在两轮保持合法状态的 3,138 个共同 canonical 行上，跨轮中心化核对齐为全网 **0.488**、预测层 **0.872**、骨干 **0.487**、条件模块 **0.997**。这些结果支持全网几何漂移主要集中在骨干参数组，并说明高度稳定的条件核仍提供与全网显著不同的选点排序。小池相同 80 行分别为 0.605、0.848、0.605、0.998，漂移的相对顺序一致。[全池图](results/layerwise_full/layerwise_ivrs.png) · [小池图](results/layerwise_subpool/layerwise_ivrs.png)

## 匹配条件轴的 Jacobian 灵敏度

只使用 L∪U 的公开特征取单因素严格对比。重复条件级取平均 Jacobian 后做差，再计算两端点 sketch 差的 RMS，下表为配对中位数。结构对照固定所有已记录实验条件，在每个支持组比较按 canonical 顺序出现的前两个不同分子。数值使用各模块该状态的平均核对角元来统一尺度，因此表达同尺度几何方向灵敏度；原始 q50 条件响应与真实重训效应仍须由独立机制分析评价。[L333 逐对结果](results/layerwise_full/L333_contrasts.csv) · [L525 逐对结果](results/layerwise_full/L525_contrasts.csv)

| 轴（两状态配对数相同） | 全网 L333 / L525 | 预测层 L333 / L525 | 图骨干 L333 / L525 | 条件模块 L333 / L525 |
| --- | ---: | ---: | ---: | ---: |
| EA 分数（6,829） | 77.797 / 98.158 | 56.715 / 86.902 | 77.853 / 98.168 | 13.908 / 24.150 |
| 上样体积（2,315） | 0.014 / 0.019 | 0.037 / 0.216 | 0.000 / 0.000 | 9.987 / 15.993 |
| 上样溶剂体积（7） | 0.007 / 0.008 | 0.034 / 0.081 | 0.000 / 0.000 | 4.428 / 6.981 |
| 上样溶剂身份（12） | 0.129 / 0.150 | 0.796 / 1.105 | 0.000 / 0.000 | 82.334 / 143.991 |
| 匹配条件的分子结构（116） | 65.911 / 107.022 | 49.991 / 77.302 | 65.723 / 106.988 | 0.000 / 0.000 |
| 流速（185） | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

条件模块对两类上样体积以及上样溶剂身份的几何敏感度集中，结构和流速对照给出接近零的结果。几何信号与实际模块输入吻合，流速在这份模型输入中未使用。条件量级均为等迹缩放后结果，且上样溶剂体积和身份的严格对照分别只有 7、12 个。条件模块如果用于测量可能改善的物理方向，需要控制分子覆盖，并以实际条件差值误差验证。[条件模块源码](../../src/qgeognn_al/schemas/conditions.py) · [错设研究的物理结果](../model_misspecification_scientific_al_20261207/phase2_model_blind_spots/PHYSICAL_RESPONSE_AUDIT.md)

## 证据与复现

预测层目前有低成本和策略差异两项实测；条件模块有方向特异性和低成本两项实测；骨干不节省提取时间，全网 IVR 目标差异也很小。条件模块仍适合作为独立物理对照，重点在严格条件差值指标。新增预测层完整重训如下。

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 \
  python -m research.numerical_al_v5_training_dynamics_20261208.layerwise_audit \
  --l333 <verified-common-round-00-directory> \
  --l525 <verified-N0-round-06-directory> \
  --full-pool --output <new-result-directory>
python -m research.numerical_al_v5_training_dynamics_20261208.plot_layerwise_audit \
  <result-directory>/receipt.json <result-directory>/layerwise_ivrs.png
```

省略 `--full-pool` 可得到固定小池，`--save-banks` 可保存归一化 bank。输入目录须包括 `fit_receipt.json`、`model/best.pt`、`labeled_indices.npy`、`unlabeled_indices.npy`。已实际运行的参数、Python 环境、数据顺序和输出 SHA-256 记录于回执。[全池回执](results/layerwise_full/receipt.json) · [历史工件位置](BASELINE_INVENTORY.md)

## 四次真实 CPU 冷启动

用隔离的同设备 CPU 重训，四组 B32 分别封存后再揭示。两个对照共享原 RNG、初始化、训练损失、尺度和早停；EIT 的设备资格独立。本次比较仅为 seed 157 的 CPU 冻结状态检验。

| 源状态 | 全网 B32 终点 NRMSE | 预测层 B32 终点 NRMSE | 预测层配对差 | 全网 / 预测层真实训练秒数 |
|---|---:|---:|---:|---:|
| L333 → L365 | 0.70801 | 0.70604 | −0.00197 | 96.0 / 155.0 |
| N0 自有 L525 → L557 | 0.48068 | 0.48636 | +0.00568 | 112.8 / 115.5 |

预测头约六倍快的结果只涉及梯度提取。真实训练时长同批次的早停 epoch 相关。初期 V2 RMSE 从 9.216 到 9.031 mL，V1 从 4.653 到 4.716 mL。晚期两端点 RMSE 都略升。现有两点证据不足以推进为跨 seed 正式臂。

[菜单封存](results/layerwise_cpu_refits/sealed_pair_menu.json) · [全拟合指标](results/layerwise_cpu_refits/matches.csv) · [条件差值检查](results/layerwise_cpu_refits/condition_contrast_summary.csv) · [性能与训练开销](results/layerwise_cpu_refits/matched_layerwise_refit.png)
