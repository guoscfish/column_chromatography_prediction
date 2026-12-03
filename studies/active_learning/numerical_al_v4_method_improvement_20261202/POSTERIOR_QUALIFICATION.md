# Residual-aware Gradient-IVR 后验资格

**Hold。** R0–R3 可以用于冻结状态的 acquisition 敏感性筛查。V4 当前缺少独立的概率验证和真实重训证据，尚未取得概率资格或 Phase C 推进资格。

## 历史 R0 的经验表现

V2 的 `stage_a_raw_no_rms` 与 V3 的 R0 同用未做全局 RMS 缩放的、按 L333 端点尺度归一化的全网络 q50 CountSketch，且 `P0 = I`、`R = I`。五个共同 L333 checkpoint 各有 416 条 development validation。下表按 seed 等权汇总，联合 NLL 与单端点 NLL 使用固定归一化坐标。Spearman 对绝对残差和残差平方给出同一排序。

| 历史设定 | V1 / V2 名义 80% 覆盖率 | V1 / V2 边际 NLL | latent variance 与残差平方 Spearman | 跨行条件化前 → 后联合 NLL |
|---|---:|---:|---:|---:|
| R0，原始归一化 Jacobian | 99.62% / 99.62% | 1.988 / 1.864 | 0.457 / 0.512 | 3.649 → 2.710 |
| 单位噪声，另做 U 内 RMS 缩放 | 95.19% / 95.43% | 1.204 / 1.181 | 0.511 / 0.504 | 2.347 → 2.327 |
| 对照，RMS 缩放后取 `R = 0.25 I` | 87.93% / 88.70% | 1.102 / 1.060 | 0.517 / 0.509 | — |

单位噪声 R0 的 80% 区间明显过宽。历史跨行条件化 NLL 有改善空间，V1/V2 经验残差相关在五个 seed 间为 0.690–0.867。历史区间平均宽度未在边际汇总表保存。均值方差的平方根无法复原逐行区间平均宽度。上述 development validation 曾参与 checkpoint 选择，归档资格为 `EXPLORATORY_VALIDATION_REUSED`。[边际诊断](../numerical_al_v2_20261127/frozen_results/gradient_qualification_marginal.csv) · [跨行条件化](../numerical_al_v2_20261127/frozen_results/gradient_qualification_development_joint.csv) · [资格回执](../numerical_al_v2_20261127/frozen_results/gradient_qualification_receipt.json)

## V4 噪声估计和数值资格

对已揭示 L 的双端点归一化残差做中心化，令样本协方差为 `Σ̂`。`R0 = I`，`R1 = tr(Σ̂) I/2`，`R2 = diag(Σ̂)`。R1/R2 的最小方差取 `1e-8`。R3 将非对角协方差向零收缩，保留对角方差并加 `1e-8 I`。令 `ĉ` 为样本协方差的非对角元素，`α = clip(Var̂(ĉ)/ĉ², 0, 1)`，`ĉ = 0` 时取 `α = 1`。`Var̂(ĉ)` 用同一分子内中心化残差乘积的簇和计算，允许同分子内的依赖。每个候选矩阵通过 Cholesky 检查并记录特征值和条件数。残差尺度同时包含预测偏差、未解释信号和测量噪声。

冻结状态筛查在每个 seed 的 L333、L813 Gradient-IVR 状态使用 5 折 canonical-SMILES 分组。每个 ridge 拟合只用另外四折的 L，标准化参数和截距也只从这些折计算。输入是当前 QGeoGNN 的 128 维 latent，该 encoder 的拟合已见过完整 L，因而留出折的标签可通过表示影响预测。分子留出还改变了相对 row-level 部署的估计目标。该筛查用于检验 score 排序、B32 overlap 和数值稳定性。报告 `grouped_ridge_oof` 的 5 次为辅助代理拟合，无 QGeoGNN cross-fitting。[实现](residuals.py) · [解析和独立重算测试](tests/test_residuals.py)

保持 `P0 = I`，统一使用 Current-U 和相同 L333 归一化。对 `a, b > 0`，若令 `J′ = a J`、`R′ = b R`、`P0′ = (a²/b) P0`，则条件协方差乘以 `b/a²`，参考矩阵乘以 `a²`，risk 与每步 marginal gain 同乘 `b`。因此全局等价缩放保持排序和 B32。保留单位先验时，改变 R 或改变 J 的尺度会改变数据项与先验的相对强度。双端点的非标量 R 还改变端点方向上的加权。[缩放回归测试](tests/test_ivr.py)

## 独立验证状态

| 项目 | 当前证据 |
|---|---|
| SPD、矩阵条件数、边际收益 | 解析测试、直接 Cholesky 对照和冻结状态审计 |
| 双端点 NLL、名义 coverage、区间宽度、误差与方差的排序相关 | 有评分实现，R0 有 V2 探索性 development 记录，V4 的 R1–R3 独立留出尚待验证 |
| 跨行条件预测 | 小型直接 joint-Gaussian 对照通过，V2 在曾用于 checkpoint 选择的 development 行上有条件化记录 |
| 下一轮真实 QGeoGNN 重训收益 | R1–R3 待 Phase C 验证 |

正式概率评估需要在对每折重新拟合完整模型后估计 residual covariance。优先将 25 次完整资格拟合额度用于冻结的 L813 窗口，每 seed 5 折，并单独计量成本。估计 R、模型 checkpoint 选择与最终概率评分应有互相隔离的响应支持。区间覆盖、区间宽度、联合 NLL 和跨行条件预测按每个 seed 报告，同时保留同方差、prediction-magnitude 对照。概率评分和 acquisition 重训收益分别验收。原 test labels 保持封存。[冻结配置](FROZEN_CONFIG.json)

## V4 冻结噪声筛查

Gradient-IVR 自有 L333 和 L813 的十个冻结状态使用当前已获 L 上的分子分组 latent ridge OOF 代理。相对 R0 的 B32 交集中位数为 R1 27.5、R2 21.5、R3 21.5，范围分别为 15–32、16–30、16–30。R2 最大条件数 4.13，R3 为 4.70。R3 相对 R2 的增量证据较弱。完整协方差、收缩强度、分折审计和排序见逐状态表。[R0–R3 诊断](diagnostics/frozen_posterior.csv)

L685 的实际硬件 replay 每 seed 整轮 35.2–49.0 秒。按五折、五 seed 计，主拟合粗估 15–21 分钟，另计独立概率验证、数据准备与梯度计算。按分子分组估计侧重未见分子外推。Frozen encoder 曾使用当前 L 的标签，其 OOF 结果只用于 V4 采集敏感性。独立概率资格、附带扰动幅度预测，以及真实重训效能保持 Hold。
