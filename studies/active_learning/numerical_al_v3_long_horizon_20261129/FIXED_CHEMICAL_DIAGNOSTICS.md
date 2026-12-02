# 固定化学覆盖的离线资格验证

**资格通过。** 9 项单元测试通过。5 个 seed 的共享 L333 均核验 canonical 行号、样本 ID、分割、共同 checkpoint、有序 L/U 和合法 B32。另有 20 个 Random 冻结状态通过矩阵与尺度检查。全部使用冻结记录和可观测特征。新增主拟合、辅助拟合、标签揭示、原始测试标签访问和付费 API 调用均为 0。[SHA-256 回执](chemical_diagnostics/receipt.json)

## 正式选样定义

沿用 V2 的三个等权距离组件。结构使用 2048 位 radius 2 Morgan 指纹及 Tanimoto 距离。描述符为分子量、LogP、TPSA、供氢体与受氢体数、可旋转键数。实验条件使用 EA fraction、上样体积、上样溶剂体积和上样溶剂类别。连续描述符与条件各自以当前 L 估计均值和总体标准差，零标准差用 1。连续条件的标准化平方欧氏距离与溶剂不匹配先各自按全 L/U 矩阵均值归一，再等权合成条件距离。三个组件分别按全 L/U 均值归一后等权合成，零均值组件保持为零。

距离仅依赖这组可观测特征和 L/U 支持。以全部 L 为起始中心，每步取当前离最近中心最远的可用 U 行，更新所有候选的最近中心距离。并列时优先当前 U 中行序较早的候选。完全重复的特征可拥有不同实验 ID，选样仍保证 32 个 ID 唯一且各只选一次。合成矩阵为全零时，按 U 顺序消耗合法候选。生产选样未访问候选响应、神经网络、集成得分、梯度或 LLM。五个 seed 的 L333 选点顺序逐行复现了 V2 的冻结输出。[实现](fixed_chemical.py) · [资格测试](tests/test_fixed_chemical.py) · [V2 冻结输出](../numerical_al_v2_20261127/frozen_results/representation_batches.csv)

## 尺度敏感性

在相同的五条历史 Random 轨迹上，比较当前 L 标准化与固定由 L333 标准化，始终使用同一当前 U 和同一当前 L 中心。每个有序 L/U 均通过历史合同 hash。40 个矩阵配置全部有限、非负、对称，最大对角线残差为 1.66×10⁻¹⁵。L333 两个尺度计算共享矩阵。所有后续 15 个状态至少有一条实际选择 ID 差异。正式轨迹保留已有的当前 L 标准化，避免改变 V2 的定义。[逐状态尺度记录](chemical_diagnostics/scale_sensitivity.csv)

| 当前预算 | 动态与固定 L333 尺度的平均 B32 交集 | 五个种子范围 |
| --- | ---: | ---: |
| L333 | 32.0 | 32–32 |
| L525 | 29.0 | 25–31 |
| L813 | 26.8 | 26–29 |
| L1005 | 27.4 | 25–30 |

## 共享 L333 的首批对比

表中前五种是封存的 A100 Stage A 实际 B32，PureLLM 是同初始 checkpoint、同分割和 L/U 的已接受首批，Fixed Chemical 是本轮离线计算的待选批次。前五个指标是五个 seed 的等权平均，严格单因素对为五个 seed 的合计。化学半径以共享 U 到 L∪B 最近距离的均值评估，latent 半径使用已绑定同一冻结 checkpoint 的 128 维表示。严格条件对要求其余已记录分子与实验条件均相同，仅单个条件变化，物理字段缺失的行不参与该项计数。[逐 seed 指标](chemical_diagnostics/L333_batches.csv) · [有序 B32](chemical_diagnostics/L333_ordered_choices.csv) · [条件对计数](chemical_diagnostics/L333_strict_pairs.csv) · [对比图](chemical_diagnostics/L333_geometry.png)

| 首批方法 | 新分子 | 批内分子 | 同分子批内行对 | 化学均半径降幅 | latent 均半径降幅 | 新增严格单因素对，批与 L / 批内 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random32 | 5.2 | 30.2 | 1.8 | 7.03% | 7.21% | 97 / 3 |
| Hybrid K3 | 5.0 | 26.2 | 7.2 | 7.73% | 24.90% | 69 / 15 |
| CW-LCMD32 | 6.8 | 28.6 | 3.6 | 8.56% | 17.11% | 64 / 5 |
| Gradient-IVR32 | 8.0 | 29.2 | 3.2 | 10.90% | 19.14% | 60 / 3 |
| Core-set32 | 4.2 | 25.2 | 8.2 | 7.40% | 24.36% | 76 / 18 |
| PureLLM A7/M2 | 18.8 | 31.8 | 0.2 | 17.55% | 16.56% | 75 / 1 |
| Fixed Chemical Coverage32 | 21.4 | 29.0 | 3.0 | 18.41% | 8.14% | 0 / 0 |

Fixed Chemical 在 4/5 个种子选到更多新分子，说明无需神经网络或 LLM 即可得到类似的首批化学覆盖。批次平均只与 PureLLM 重合 0.8/32 行，严格条件对从 76 降至 0。以 seed 157 为例，两批没有共同 ID，分别包含 20 个和 19 个新分子，Fixed Chemical 的化学均半径降幅为 19.32%，PureLLM 为 17.71%。同一几何用于 Fixed Chemical 选点和评价，化学半径差反映该代理目标。此处没有 Fixed Chemical 重训结果。首批覆盖可以提出候选机制，但性能、选择依据和长期因果收益需要连续轨迹验证。

## 复现

在仓库根目录运行。省略 `--capture` 时仍可重做 ID、固定化学几何、条件对与尺度分析。提供 V2 `capture_frozen` 的五份 L333 捕获目录可复现表中 latent 指标，程序只从已绑定的数组包提取 latent。原 PureLLM Git 对象须可用。

```bash
KMP_DUPLICATE_LIB_OK=TRUE python -m pytest -q \
  studies/active_learning/numerical_al_v3_long_horizon_20261129/tests/test_fixed_chemical.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 KMP_DUPLICATE_LIB_OK=TRUE \
  python -m studies.active_learning.numerical_al_v3_long_horizon_20261129.chemical_diagnostics \
  --capture /private/tmp/numerical-al-v2-capture \
  --output /private/tmp/numerical-al-v3-chemical-replay
```
