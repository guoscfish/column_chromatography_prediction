# 学习曲线和同状态分支核验

## A · 历史五 seed、L333–L1005

| 策略 | raw AULC | L1005 NRMSE | 每 seed 误差回升次数范围 |
|---|---:|---:|---:|
| Random32 | 0.614742107 | 0.513940305 | 6–11 |
| Raw Gradient-LCMD32 | 0.462549167 | 0.366328380 | 4–8 |
| Numerical Hybrid32 | 0.438419516 | 0.351918283 | 3–8 |
| New CW-Free32 | 0.532876497 | 0.378752045 | 5–8 |

逐点采用综合诊断 `tables/round_metrics.csv` 并核对 F08 留存逐点表，共 4 方法 × 5 seed × 22 点。01 和 03 所用的数字为展示精度。每 seed 的 V1、V2 验证 RMSE 分别除以该 seed 初始 L333 的固定总体标准差，再取两个比值的均方根。每 seed 单独用全部真实预算点做梯形积分，除以 672，随后五 seed 等权平均。训练预算以训练行计数，416 个共用验证行各自参与 checkpoint 选择。各 seed 的 Row 划分可能重叠。Numerical Hybrid32 使用三初始化的 q50 分歧筛当轮前 25%，再取 latent 覆盖。CW16+LLM16 见独立的 P15。

## B · 历史五 seed、L333–L1485

| 策略 | raw AULC | L1485 NRMSE | 每 seed 误差回升次数范围 |
|---|---:|---:|---:|
| CW-LCMD32 | 0.406500706 | 0.339060884 | 10–14 |
| Historical CW-Free32 | 0.439159120 | 0.334085042 | 9–14 |
| New CW-Free32 | 0.454194725 | 0.322702788 | 10–13 |
| NoCW-Free32 | 0.445808616 | 0.349298587 | 10–17 |

复算 4 方法 × 5 seed × 37 点，逐点核对既有 LLM 行为审计曲线和三个对应的原验证曲线档。除以预算跨度 1152。F01 原图展示逐点均值和 ±1 seed 样本标准差。F02 展示逐 seed 成对数值与等权均值。New 对 CW-LCMD 的 AULC 五 seed 均较高，终点 4/5 较低。Random 五 seed 对照来自短窗。

Historical 的 157 与 6101 有 Astra/high 前缀，自选前 L525、L653 起使用 Sol/xhigh，157 的 r5 有一次人工 ID 抄写修正且该次服务端模型身份未知。其余三 seed 自 L333 使用 Sol/xhigh。New 和 NoCW 的后续采样历史、纠错机制和运行日期有差别。NoCW 移除显式 CW 输入和说明，保留点预测、分位数宽度及其他数值条件。此比较保留观察性解释。

## C · P12 共图资格

| 需要控制的项目 | 已核证据 | 呈现决定 |
|---|---|---|
| 初始状态与 Row 划分 | 历史四策略在每个 seed 的 L333 checkpoint SHA256、训练/验证 ID 与初始化哈希吻合。GP 两臂的 10 份 L333 复用凭证对应五份历史初态的原 SHA256，原始 L/U 合同和划分哈希亦见冻结依赖。 | 可以说明共有历史初态和 Row 规模。 |
| 预测器、尺度、重训、选模 | 210 个 GP 训练状态中，完整训练配置与历史同 seed L333 合同逐字典相等，固定 V1/V2 尺度也精确相等。两边记录 QGeoGNN-V2（458,952 参数）、每轮 scratch、独立训练 RNG、Adam 0.001、weight decay 0、训练 batch 2048、最多 1000 epoch、patience 100、用 combined validation NRMSE 选 checkpoint。GP 曲线每点另以两物理 RMSE 和固定尺度复算。 | 两面板同报 Row 验证 NRMSE 和同一预算窗，保留独立坐标。 |
| 采集和历史研究角色 | 历史曲线含随机、梯度覆盖、分歧后 latent 覆盖及独立 LLM 重跑。EPIG 和 GP-IVR 是预定同一 GP 模型规则、同 P1 目标分布及 B32 条件贪心的配对；每个 arm 在当前合法 L 重新拟合代理，先冻结选择再揭示。验证集已反复暴露，且 GP 概率资格未全部达到。 | P12 左为历史基线，右为 GP 配对开发实验。右图支持同一 GP 规则下的差异；跨图作历史背景描述。 |
| Gradient-MaxDet | 本机验证摘要终点（157/887/2357/6101/12203）为 **1005/909/973/1005/1005**，每条按 32 递增无断档。五 seed 共同窗至 L909，验证 AULC/终点为 **0.510731863/0.414029641**。旧两 seed 全程冻结报告与上述五 seed 验证档有各自口径。 | P12 无 MaxDet L1005 五 seed 曲线。 |
| Historical Kernel-IVR | 105 个本机逐轮验证拟合审计与五份历史 L333 复用点支持同一 Row/scratch 协议，观察窗至 L1005。五 seed **验证** AULC/终点为 **0.472446393/0.373631491**。原报告公布的 **0.500070/0.395913** 是全局冻结后测试汇总，口径可由原报告代码 `ivr_study.py` 的 `report()` 追溯。历史代理是端点缩放的 512D CountSketch、单全局 RMS 缩放、单位先验精度和单位观测噪声的标量梯度核。 | 作为额外历史核验记录。GP-IVR 标签专用于 Matérn GP 方法。 |
| BALD | 同后验上的历史离线选样诊断可用。 | P12 的正式轨迹使用已完成的下游拟合。 |

本机历史 Kernel-IVR 和 MaxDet 个别逐轮文件是 Git 忽略的运行产物。校验所用的 SHA256 见 `numeric_learning_provenance.json`，供不带本地运行档的 GitHub 副本追溯。`numeric_additional_validation_curves.csv` 只保留验证汇总点及源路径。

## D · EPIG/GP-IVR

| 模型 | raw AULC | L1005 NRMSE | 后续拟合 | 每 seed 误差回升次数范围 |
|---|---:|---:|---:|---:|
| EPIG | 0.586358632 | 0.504028225 | 105/105 | 6–8 |
| GP-IVR | 0.601630982 | 0.521266741 | 105/105 | 4–9 |

逐项核对 220 个归档拟合凭证、220 个模型审计与 210 个后续训练状态的封存 SHA256。拟合凭证中的 checkpoint 哈希与模型审计、曲线表吻合。每 seed 两个复用基线记录不计入新拟合。配对 EPIG−GP-IVR 平均 AULC 差 **−0.0152723498404**，约为 GP-IVR 均值的 −2.54%，五 seed 全部为负。终点仅 157、12203 较低。每臂 5 × 22 个档点全部保留原始波动。较早的 `VERIFICATION.json` 是运行中快照，当前完成状态以 `reporting_manifest.json`、拟合凭证和 `RESULTS.md` 为准。

方法为预定 F0 29 坐标、PCA≤16、独立输出的等方性 Matérn-3/2 GP，当前已标训练集拟合的常均值和同方差高斯噪声，优化最多 60 次迭代、单起点。完整 P1 为 3330 个 outer-training X 的目标分布，包含观测过的 X 上的独立未来重复观测。两臂都用 B32 条件贪心。GP-IVR 方差以 L333 固定尺度下的两个端点加权。原五 seed GP 概率资格未全部通过，原门槛保持不变。五个同 L333 后验的完整 P1 离线检查给出单点排序 Spearman **0.964184–0.993901** 和 **21–25/32** 的条件贪心批次重合，属于已冻结代理层证据。

## E · Same-state branching

两个 seed（157、6101）× 两条来源（Gradient-LCMD、Kernel-IVR）× 两个基准预算（L429 对应 r3，L653 对应 r10），每锚点按三种策略各生成两批，核对 24 条分支、48 份既有验证拟合摘要。P13 使用冻结后已发布的 `branch_results.csv` 测试端**聚合指标**，按同锚点重算 `(E0 + 2×E32 + E64) / 4` 和三个 winner，再与 `winner_matrix.csv` 逐项比对。输入只到分支汇总和来源合同。

8 锚点 short-AULC 最小的策略为 LCMD 4、Kernel-IVR 4、MaxDet 0。第一批 NRMSE@+32 与第二批 NRMSE@+64 的赢家有 5/8 次变化。因为同一锚点的起始误差相同，单批 AULC 与 +32 NRMSE 的排序一致。两批 short-AULC 与 +64 端点各有独立的赢家列。报告对应的短程结果用于说明状态依赖，动态策略的收益与固定切换点仍待独立检验。

## 复算与出图

- 保留完整本机研究档时，由 `scripts/audit_numeric_learning.py` 复算 P06/P12/P13 两类曲线和分支资料。它只读取审计记录、合同和已发布聚合资料。
- `scripts/plot_numeric_learning.py` 使用交付包内 `plots/*_plot_data.csv` 和对应 `source_audit` 指标表即可离线渲染。需要 Matplotlib 和中文字体。Mac 使用黑体，其他平台可设置 `ADVISOR_CJK_FONT` 指向 Noto Sans CJK SC 字体。SVG 保留可编辑文本。Work 将文字作独立对象重排时，可使用思源黑体或等宽相近的中文黑体。
- P06 新版主图使用 `plots/P06_combined_learning_curves_plot_data.csv` 共 850 点。四种历史策略保留 L333–L1485，Random32 的五 seed 共同窗止于 L1005。Random 的 seed 157/6101 另有真实记录到 L1549，887/2357/12203 截止 L1005。新图全程固定五 seed。F02 仍沿用上次归档图，旧 F01 保存在原图源目录。`numeric_P06_long_curve_data.csv` 与 `numeric_learning_seed_metrics.csv` 保存本次校验逐点源和逐 seed 数据。
