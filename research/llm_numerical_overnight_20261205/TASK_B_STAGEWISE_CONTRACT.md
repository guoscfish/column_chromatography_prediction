# Task B L525 分阶段主动学习审计与实验合同

五个历史 PureLLM A7/M2 的真实 L525 权重、批次顺序和揭示反馈都可从正式归档取得。历史 L525 均由 RTX 3090 拟合，已通过旧 GPU 权重的 CPU 载入与指标回放，拟用的物理 A100 仍须做这五个具体状态的推理资格检查。短窗使用冻结的历史早期选点，估计在相同 L525 上接入 Gradient-IVR 的收益，以从 L333 自行选点的 Current-U Gradient-IVR 比较整条策略路径。

## 来源和可比性

| 项目 | 已核对的证据 | 开跑时核对 |
| --- | --- | --- |
| 真实权重与有序 L/U | 正式提交 `1dbbdee0a732fad48156d957805c6b8a115bc575` 下 `reports/purellm_a7_final_20261130/archives/seed_<seed>_fits_00-12.tar.gz`。`seed_<seed>/L525/fit/best.pt` 是实际被下一轮使用的模型。由 split 的有序 L333/U0 追加六个已接受 B32，并从 U 稳定删除相应 ID。`observed_ids.json` 是成员表，归档 `fit_scope.json` 绑定两个顺序。L525 有 525 条已标注和 2805 条候选 | 权重文件 SHA 与 tensor-state hash、有序 L/U 哈希、dataset/split、C/O 到 canonical 行映射、验证 ID 顺序均匹配。确认 3330 外层训练行无重叠或遗漏 |
| 可用标签与初始化 | 前六轮各自的 `authorized_feedback.json` 对应六批 192 条已揭示标签，L525 的该文件只含最后 32 条。L333 标签可从共享初始状态取得。归档 `fit_audit.json` 和 `fit_scope.json` 提供固定初始化与训练合同的绑定 | 按轮匹配 192 个唯一 feedback ID、值及冻结清单哈希。记录每 seed 初始 333 标签、初始化参数 hash、数据尺度和特征预处理哈希。使用本臂的标签可见性账本 |
| 现有 A100 资格 | V4 `GPU-96f867df-160e-9c31-0c4c-de29195f6d70` 曾对五 seed Random L685 做同协议重放，权重逐张量一致且开发 NRMSE 差为零。A7 只已有 L333 同权重起点比较和 L365 历史首批 A100 复拟。旧前缀和局部窗口涉及 3090、A100 SXM4、A100 PCIe | 重新记录实际 UUID、驱动、CUDA、Torch、PyG、RDKit、精度和确定性开关。绑定独占物理卡锁，核对 GPFS 资源。L525 原权重 `strict=True` 载入并核对模型键、shape、dtype 和 tensor hash。用有序 U 和固定 416 行开发集推理，对比有序 q50、尺度化开发指标及已有预测的误差 |
| 自有 IVR 轨迹 | V3 与 V4 Phase A 的 Current-U IVR 在 L333–525 的 35 个逐 seed 节点 checkpoint SHA 和开发指标一致。V4 本机 L525 已对照归档 CUDA bank 重放，五个 seed 有序 B32 均 32/32 | 默认使用 V4 同一 UUID 认证的自有 L525 状态及 L333–525 前缀。复用首批 bank 时核对 checkpoint、L/U、数值配置、bank 的来源散列和有序 B32。各轮继续从该臂自己的模型和 U 重新选 |

历史 L525 回放的 `q50` 在验证集的 V1/V2 RMSE 与历史值比较。复用 V3 的硬件标准，combined NRMSE 绝对差 ≤ `1e-5`，尺度化单端点 RMSE/MAE 和 R² 绝对差 ≤ `1e-4`，并逐行记录预测偏差及 L525 bank 重算的选点稳定性。候选 row、顺序、数值尺度和已揭示标签身份要求完全匹配。原权重可读且前向一致时，从真实原权重出发。若仅硬件数值资格失败，可按预先批准的上限，用原有序 L525、原训练合同和固定初始化做同卡桥接。三个历史起源臂须共同采用同一桥接状态，原权重实发曲线和桥接曲线分别标识。若发现身份、标签、顺序、合同或源码无法核对，停止该 seed 并出具失败回执。 [历史轨迹回放](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/purellm_longitudinal_replay.py) · [A100 证明及适用范围](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/HARDWARE_COMPATIBILITY.md) · [V3 数值容差](../../studies/active_learning/numerical_al_v2_20261127/CUDA_HARDWARE_PARITY_CONFIG.json) · [IVR L525 交叉核验](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/local_l525_ivr_crosscheck.json)

五 seed 核验回执保留权重、数据划分、有序 L/U、初始化、固定尺度、历史六次反馈和后续九批的绑定。旧权重可直接从 Git 对象验字节。以下命令得到 seed 157 的 SHA-256，其他四个 seed 使用同样的成员路径规则。 [交接核验回执](stagewise_anchor_evidence.json)

```sh
git show 1dbbdee0a732fad48156d957805c6b8a115bc575:reports/purellm_a7_final_20261130/archives/seed_157_fits_00-12.tar.gz |
  tar -xOzf - seed_157/L525/fit/best.pt | shasum -a 256
```

## 四臂和配对解释

五个 seed 为 157、887、2357、6101、12203。窗口 L525→L813 每臂九个接受 B32，分别在 L557、589、621、653、685、717、749、781、813 得到新点。全部实验不新增 LLM 调用。

| 臂 | L333→525 | L525→813 | 解释 |
| --- | --- | --- | --- |
| 1 Historical PureLLM A7/M2 | 真实历史前缀，保留原人工修复和归档恢复标签 | 原九批逐序回放，保存原始验证曲线。同时在目标 A100 对原九批重新拟合 | 原曲线记录已发生的实验，同卡回放作为臂 3 的共同起源对照 |
| 2 Current-U Gradient-IVR | 来自已核验的自有 IVR 前缀与 L525 | 在目标 A100 上各轮按自己的当前 U、当前权重重新计算并选点 | 从 L333 比较累积策略路径，交接起点与臂 3 不同 |
| 3 Historical PureLLM L525 → Current-U Gradient-IVR | 与臂 1 同状态 | 交接后从真实 L525 权重计算首次 bank，之后按自身当前状态选点 | 同起源比较交接对真实旧后续批的收益 |
| 4 Historical PureLLM L525 → Random | 与臂 1 同状态 | 用有序 U525 生成一次固定均匀无放回排列，取九个连续 32 位片段 | 控制继承强前缀后，数值后缀相对随机的额外收益 |

主要比较是臂 3 对臂 1 同卡回放，同起点检验切换是否改善历史继续。臂 3 对臂 4 是同起点的后段选点对照。臂 3 对臂 2 是从 L333 的完整政策比较，重点是同等预算下交接策略能否保持总收益。历史继续臂含已发生的本地编辑、定制请求与归档恢复，采用这一实际轨迹的名称，保留逐批干预标记。原始存档和同卡重训有独立序列与成本。 [历史干预审计](../../reports/PURELLM_A7_EXTERNAL_INTERVENTION_AUDIT_20261130.md) · [已归档逐轮行为](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/behavior/round_behavior.csv)

## 选点及训练代码审计

- **Gradient-IVR** 沿用 V4 `current_gradient_bank` 和 `select_gradient_ivr`。对 `q50` 的两输出提取 Jacobian，维度 512 的固定 CountSketch 使用 `seed+4000037`，按该 seed 的 L333 总体端点标准差归一化。bank 顺序为 `L || U`，用已揭示 L 建 posterior，先验精度 1，观测噪声 `I₂`。参考分布为当轮 U 上均匀行权重，两端点各 0.5。贪心 B32，平手按原 U 顺序，不能替换成 Fixed-U0。每个状态绑定权重、算法、配置、顺序、数值及 bank 散列后才允许复用。 [当前 IVR 实现](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/ivr.py#L45) · [现行驱动的选点与封存](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/run_v4.py#L143)
- **Random** 沿用 `deterministic_random_permutation` 的 NumPy PCG64。在有序 U525 上用 `seed*1000003+900001` 派生排列，记录 NumPy 版本、初态及完整排列哈希。用局部轮次 `j=0…8` 的切片 `[32*j:32*(j+1)]`。原 Random helper 会验证从 L333 起的 Random 前缀，直接传入历史 LLM 前缀或沿用全局轮次切片会失败。 [原 Random 逻辑](../../src/qgeognn_al/active_learning_v2/sequential_acquisition.py#L21) · [V3 全局轮次验证](../../studies/active_learning/numerical_al_v3_long_horizon_20261129/run_v3.py#L451)
- **训练** 沿用 QGeoGNN-v2 458952 参数、原 Row-level 4g 输入及 scaler，Adam 学习率 0.001、weight decay 0、batch 2048、最多 1000 epoch、patience 100，q10/q90 pinball、q50 MSE 和 crossing penalty。所有新拟合从该 seed 的固定初始化冷启动，`initialization_seed=seed+2000003`，`training_seed=seed+3000017`，每 epoch 的顺序 RNG 为 `default_rng(training_seed*10000+epoch)`。验证集和尺度取原协议。outer-train X 用于无监督特征变换，端点标准差仅用 L333 标签，始终以原 mL 单位汇报 RMSE。训练输入依次为 `L_new = L_old || B32`，`U_new = U_old` 保序删除 B32。 [训练合同](../../src/qgeognn_al/active_learning_v2/benchmark_protocol.py#L25) · [初始化、尺度与拟合](../../src/qgeognn_al/active_learning_v2/runner.py) · [训练 RNG 和损失](../../src/qgeognn_al/training/predictor.py)
- **执行入口** V4 原入口限制阶段和起源，已归档的 PureLLM 同卡重放只覆盖首批。另用研究专用短窗入口复用 V4 封存与 V3 transition 验证，注册历史 A7 起源和本地 Random 轮次。每轮先验证 32 个唯一候选全在当前 U，封存有序 B32，再由揭示接口读取正好这 32 个标签并提交模型。历史继续臂也逐轮执行同一接口。模型及 L/U 回执按 seed、臂、预算原子提交，可从已验证断点续跑。预测显式传 416 行开发集索引，标记正确 role，避免 runner 默认预测 test 及当前 U 的通用角色标记。开发过程不读封存测试标签，不用其他臂已揭示的候选标签。 [V4 阶段配置](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/run_v4.py) · [预测默认入口](../../src/qgeognn_al/active_learning_v2/sequential_runner.py#L225)

## 结果、覆盖和统计

- **学习曲线** 每 seed 每臂报告 L333–813 的 16 点和 L525–813 的 10 点，图中标记 L525 与历史设备来源。局部主指标为 combined NRMSE 梯形积分除以 288，全曲线同时给积分除以 480。尺度为各 seed 固定的 L333 总体标准差，终点同时给 V1/V2 RMSE（mL）。报告三组比较的逐 seed 绝对及相对改善、均值、中位数、最差 seed 及方向。AULC 以完整配对为单位，缺轮明示，不插值。置信区间或符号检验仅作小样本描述。
- **早期分子探索** 使用 outer-train 的 canonical SMILES 作固定分母，报告新分子数、累计已覆盖分子、固定 Morgan/描述符几何的均值及尾部距离、分子内已有条件层次。历史 L525 五个 seed 分别覆盖 216、214、216、217、217 / 217 个分子，均值 99.54%，同期自有 IVR 为 89.86%。固定化学基线同期已达 99.17%。以 ≥98% 覆盖作为描述饱和的预先界定，切换点固定为 L525。报告 L333、365、493、525 的逐 seed 覆盖和交接时剩余可探索分子。覆盖属于现有化学空间证据，跨分子泛化需要独立验证。 [V4 历史行为和几何实现](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/history.py) · [历史机制分析](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/PURELLM_LONGITUDINAL_MECHANISM.md)
- **条件覆盖和响应** 逐轴报告候选条件层覆盖、固定物理输入几何尾距离、同分子新增层、批内和批到旧 L 的严格条件对。沿用 `validation_response` 对冻结开发集的同分子完整条件分组，除研究轴外所有其他物理键保持相同。缺失条件剔除，同一条件层的复测先平均。报告每轴每端点的 `|Δŷ − Δy|` MAE（mL）、方向准确率（真实变化绝对值 ≥0.1 mL）、近零预测比例、样本数和相对变化，重点为 PE/EA 及 `sample_volume`。0 对记缺失。流速为物理条件，模型无独立流速输入，单列该轴。 [严格对照和响应实现](../../studies/active_learning/numerical_al_v2_20261127/audit_purellm.py#L108)
- **机制判断** 在共同 L525 的相同权重和候选上用同一 IVR bank 对三个后段首批评分，报告预测风险减量及随后开发误差变化。通过与历史继续、Random 及自有 IVR 的比较判断是否同时具备交接收益和早期覆盖证据。后续跨起点或跨模型的阶段平均斜率只做描述。

## 计算量及推进标准

| 方案 | 正式新拟合 | 新梯度 bank | A100 活跃时间估算 |
| --- | ---: | ---: | ---: |
| 两个交接臂的最低新增量，其他两臂仅归档对照 | 90 | 45 | 4.8–6.4 GPU·小时 |
| 推荐默认，四臂后段在同一 A100，历史九批原序重训 | 180 | 至多 90 | 9.5–12.8 GPU·小时 |
| 上限含必要 L525 同卡桥接，原点和桥接点分别报告 | 190 | 至多 90 个正式 bank | 9.7–13.0 GPU·小时 |

预算依据为历史每次梯度提取 290–325 秒、IVR 选择 1.5–4.5 秒、主拟合 45–90 秒。自有 IVR 的五个首批 bank 若在实际环境中资格合格，可复用并减少五次提取。另计 A100 推理资格检查、几何诊断、I/O 及排队时间，建议预留至多约 16 小时单卡运行窗口，卡时单价以租约为准。Random 和原历史批回放不新增收集梯度。全程新增 API 请求和费用均为零。 [V4 计算台账](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/COMPUTE_LEDGER.json) · [V4 逐轮数据](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/results/per_round.csv)

独立报告历史 API 使用量。L333→525 前缀有完整用量的 34 个答复共 8619390 输入和 461307 输出 token。L525→813 历史后缀另有 68 个答复共 16377507 输入和 712456 输出 token。前缀 270 次确认派发另有 2 次额外传输确认派发，后缀 239 次确认派发。缺失失败账单，已知 token 为下界，实际货币金额未知。臂 1 使用历史全段成本，臂 3 和臂 4 继承历史前缀成本，臂 2 无历史 LLM 成本。每臂同时报告实际梯度提取、选点、训练、桥接和开发诊断时间。 [历史回复归档](https://github.com/guoscfish/column_chromatography_prediction/tree/1dbbdee0a732fad48156d957805c6b8a115bc575/reports/purellm_a7_final_20261130/replies)

先以全部五 seed 身份、设备、RNG 和标签访问检查合格为前提。建议预先锁定以下推进阈值，达到后才启动切换点研究。

- 对臂 1 同卡回放及臂 4 两个共同起点对照，各自要求臂 3 的平均局部 AULC 绝对降低 ≥0.01，至少 4/5 seed AULC 改善。
- 与臂 1 同卡回放比较，平均终点 NRMSE 相对恶化不超过 1%，最差 seed 不超过 3%。PE/EA 和样量每轴每端点的可计算严格响应 MAE 相对恶化不超过 5%，报告对数和缺失。臂 2 的完整曲线与交接收益同时解释。若完整 AULC 较臂 2 更差 ≥0.01，后续工作仅按开发性筛选解释。
- 达标后才比较固定 L365、L493、L525、L813 切换点。到 L813 的前三者分别需 14、10、9 个 B32 后段，L813 切换点需要更晚的共同终点。若以 L1485 验证整段预算，四个候选每 seed 分别需 35、31、30、21 个后段 B32。使用开发集选择切换点后，锁定切换点、指标、模型和判定阈值，再用未参与选择的封存划分或独立数据验证。只延长同一开发路径的结果仍作为开发扩展。当前不实现自适应切换。

待授权事项是新训练、GPU 使用量及必要桥接。本阶段仅审计已有工件及提交协议。
