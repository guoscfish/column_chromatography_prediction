# 数值方法实现审计

审计依据为 `origin/main` 3f1d9aee7、正式 CUDA source receipt、归档拟合和采集合同、原工作树中与 receipt 匹配的 adapter，以及各历史研究的入口源码与结果。问题类别为 **A 已证实 bug**、**B 合法实现的局限**、**C 尚未验证的改进假设**、**D 仅计算效率**。A 类区分算法错误、旧工程缺陷和报表错误。

## 实际 CUDA 调用链

1. `scripts/studies/run_qgeognn_cuda_three_methods.py::frozen_inputs/configure_device/run` 核对冻结输入、一个可见 GPU、FP32 IEEE、确定性计算，设置每轮和整个轨迹写入回执。其 `cuda_adapter` 搬运图张量和模型，保留 CPU 的 canonical-order 元数据，包装原训练轮次以记录每 epoch 及显存。随机和 Hybrid 使用原 `sequential_runner._acquire_next`，CW 单独分派到 `scripts/studies/qgeognn_cuda_cw_lcmd.py::acquire_next`。
2. `SequentialSeedContext.__post_init__` 以 canonical sample ID、SMILES 和冻结 partition 校对角色；`load_features` 与 `make_label_scrubbed_graphs` 构建零哨兵 y 的 base graphs，`fit_al_preprocessing` 仅接受 outer-train X 与合法 L333 truth。当前拟合由 `runner.fit_from_same_initialization` 在图副本中填入 L 与验证标签；`training/predictor.py::train_source` 从每 seed 固定初始化和训练 RNG 开始，以验证 combined NRMSE 最低的 epoch 选 `best.pt`。`predict_outputs` 的 canonical 顺序必须与期望行一致，冻结主预测来自单 checkpoint。
3. Random 用初始 U0 的一次 permutation 分批切块；`random_round_batch` 校验当前 U。Hybrid 加载当前主 checkpoint 的 latent 和 q50，额外成员的保存输出严格按 U ID 顺序比对，再由 `sequential_acquisition.v2_hybrid_select_current` 执行 Top-25% 分歧及 farthest-first。CW 校验 `L_t + U_t` 对冻结训练域的精确覆盖、有序图加载和 checkpoint bytes/state；L0 的 center/width 标准差固定，单行 VJP 重算全网 q50 梯度，经 CountSketch-512 后用 `select_current_cw_lcmd` 安装当前 L 为中心及运行 LCMD-TP。选中项从当前 U 局部索引映射为 canonical index 和 sample ID。
4. `sequential_runner.run_method_trajectory` 先保存 L/U 与本轮拟合，再写下批次及选样合同，逐项绑定 SHA-256 后才调用 `RestrictedLabelStore.freeze_acquisitions/reveal`。新样本按封存顺序追加至 L，U 保留原相对顺序，下一轮重训。正式分析器 `verify_global_freeze` 校验 15 条轨迹及 555 个轮次后开放历史测试评价。当前归档审计逐批复算局部索引、canonical map、L/U 轨迹和选择对应的授权 y 记录，仅用归档历史的最佳 epoch 验证指标重建短窗。

## 代码与科学问题分类

| ID | 类别 | 核对结论与证据 |
| --- | --- | --- |
| LCMD-01 | A | `active_learning_v2/lcmd.py::lcmd_tp_select` 在所有 remaining distance 归零时，空簇与非空簇的 `bincount` 均为 0，`argmax` 可能挑中下标更小的空簇。例如训练中心 [0, 1]、候选 [1, 1]、非空 batch size 2。冻结版本不改，研究目录版本化入口只在此边界屏蔽空簇。正式已封存轨迹没有因此失败的证据，也无需回写历史。 |
| LCMD-02 | B | Raw endpoint 拼接 sketch 与 Center/Width 拼接 sketch 对预测相关方向使用不同度量。后者以 C/W 固定标准差重新加权且在独立输出槽压缩，纯粹是获取几何；不能据此把 C/W 当主模型训练对象。该 LCMD 以各簇剩余平方距离总和选簇，是项目的 TP + CountSketch 适配。 |
| LCMD-03 | B | 25 状态旧门槛要求 mean B32 overlap ≥0.75，block 512 跨映射 0.6438、scalar 512↔2048 0.6871、scalar 512 跨映射 0.5767。对应 surrogate median regret 0.7601%、0.4002%、0.8951%，ranking 仍接近 0.99。门槛是预冻结重现条件，旧 Gate C 未跑，不能把它解释成真实下游失败。已通过的最大直接因子误差 6.8e−15 与正则化精度最大条件数 1204.948 区别于未正则化 Gram 条件数。 |
| LCMD-04 | C | Last layer、raw/CW、whitening 和多 sketch 映射会改变距离/目标风险。是否在实际 QGeoGNN 预测中保留有用信息须检查同 checkpoint 的 Gram、regret 和重训；低有效秩或高 overlap 均不能单独决定效果。 |
| LCMD-05 | D | 历史全网逐行 autograd 和 CPU `scatter_add_`，每输出将梯度从设备拉回 CPU。CW 首个 CUDA L333/157 提取 352.844 秒，选择 0.263 秒。分块 VJP/GPU sketch 必须以正确逐行实现为 oracle，特征及胜者变化不能用吞吐掩盖。 |
| HYB-01 | B | 旧 `uncertainty.ensemble_uncertainty_select` 绑定 K=3，标准化 q50 的样本方差加和给出排序。Top25 只依分歧剪枝，随后从当前所有 L 安装中心，在短名单上做 member0 latent farthest-first。它是一个合法联合启发式，分歧未校准，几何强候选可能在剪枝时丢失。 |
| HYB-02 | C | 用 K=5/10、跨成员归一化距离、全池联合选样均可构成控制。不同训练模型的 latent 未对齐，不直接平均坐标。是否增加下游收益需用同状态再训练；QBC 可以与同后验 IVR/EPIG 做目标消融。 |
| HYB-03 | D | K−1 个额外拟合属于 acquisition 成本；主预测成本和委员会额外成本分开。摘要未登记全部 extra fits 的历史表不能推导总 GPU 用量。 |
| IVR-01 | B | `ivr.py::conditional_batch_ivr` 是单标量观测模型：拼接压缩梯度、统一 RMS、`I` prior、unit noise、原 outer train 为固定均匀参考。每点 Sherman–Morrison 条件化并核对风险递减；捕捉的是代理核迹差，不是双端点观测模型。 |
| IVR-02 | B | `block_ivr.py::block_batch_ivr` 用共享 S 投影且保留同排双输出，每候选是不可拆分块，统一 Frobenius RMS、`I` prior、`I` observation noise 及等权全参考。对称 Cholesky/Woodbury 和直接重算确认所用代理的正确性，unit-noise 并非实测重复噪声。BAIT 式回删在 25 状态仅 7 状态正增益、median 0。 |
| IVR-03 | C | 分离先验精度、测量噪声和目标风险矩阵可让代理对齐 combined NRMSE²。冻结、受训 encoder 的表现及局部线性误差决定是否值得重训，数学正确性不能证明后验已校准。 |
| CW-IVR-01 | B | Portfolio runner 同 checkpoint 按原 raw/CW 两几何交替选各 16，任一 pick 都更新两目标，共享候选掩码。两 seed 各 10 新 fit；强度和 path 的隔离不足，按原规则 `NO_CLEAR_PORTFOLIO_GAIN`。 |
| CW-IVR-02 | A | 旧 post-freeze 报表因可选 `tabulate` 缺失中止 Markdown 渲染，`REPORTING_CORRECTION.md` 核对 CSV、决策、checkpoint 和测试门禁均无改变。这属于历史显示步骤失败。 |
| EPIG-01 | B | 原 Gaussian EPIG 是按目标行平均 `I(Y_target;Y_batch|L)`，条件化带 observation-noisy marginals，latent cross-covariance。v1 比较用独立目标参考样本，引入有限参考 Monte Carlo 混杂。v2 同参考复算与全量积分以控制此问题，归档 dense Gaussian oracle 支持原噪声语义。 |
| EPIG-02 | B | v1/嵌套校准未满足全五 seed 的 posterior 门槛（887、6101 仍未通过），正式神经拟合从未启动。v2 的两臂共 210 个成功的后续拟合，沿用同一 GP 建模规则而沿各自标签轨迹重估；探索性历史开发证据支持 EPIG/IVR 的目标差异，不能给 GP 补发资格。 |
| EPIG-03 | D | v2 `acquisition_v2.py::select_streaming_batch` 分块请求交叉协方差，以低内存精算整个固定目标参考，避免 U×U 全矩阵；近奇异情况下的压力条件解释边界需和速度分开。 |
| BLR-01 | B | 已有 `epig_models.BayesianLinearSurrogate` 及 v2 encoder-BLR 可行性、独立历史 GP 表示矩阵。全 L 监督的 encoder 加仅 last-layer CV 属于条件诊断。没有 cross-fitted encoder 时不能称端到端诚实 OOF。 |
| BLR-02 | C | 在同主预测尺度和噪声政策上比较 latent-BLR、full-gradient posterior 和 ensemble empirical posterior 能隔离表达与目标；NTK 增强是否改善校准仍是实证问题。 |
| AL-01 | B | 旧 E4 与 Row V2 combined NRMSE 含不同公式；不做定义和尺度匹配不能按指标同名合并。CPU 同预算与跨路径诊断也不能充当同状态 CUDA 控制。 |
| AL-02 | B | 配对对照发现 EA 方向较可预测，样品量幅度经常严重压缩，上样溶剂体积仅少数分子。模型输入含 PE/EA、上样溶剂类别、密度×样品体积、上样溶剂体积；原样品体积与密度未独立编码，流速未编码。因此真实条件差的覆盖与模型对该方向的学习能力是不同结论。 |
| AL-03 | A | 11-12 综合审计记录一次宽检索误命中带响应值的 manifest；原报告给出事件和范围界限，历史比较结果未使用这些命中值。此次将源码核查、验证归档和无标签条件数据按各自合法入口读取。 |
| AL-04 | B | 旧历史分析对已选批次的验证增益和化学近邻做观察性相关；结果受当前验证误差、轨迹阶段、起初训练样本和 seed 影响。使用当批揭示的响应可读历史，不能逆用为当批选前 utility。 |
| AL-05 | C | 用合法委员会伪标签计算 EMCM 可以测试梯度范数或方向的增量信息。平方损失的 q50 梯度与 pinball 分段导数、quantile crossing 惩罚需分开，不能以真值或一个平方残差替代六输出损失。 |

## 可追溯依据

- 实现入口 [sequential_runner.py](../../../src/qgeognn_al/active_learning_v2/sequential_runner.py)、[runner.py](../../../src/qgeognn_al/active_learning_v2/runner.py)、[predictor.py](../../../src/qgeognn_al/training/predictor.py)、[lcmd.py](../../../src/qgeognn_al/active_learning_v2/lcmd.py)、[block_ivr.py](../../../src/qgeognn_al/active_learning_v2/block_ivr.py)。
- 历史单元测试 [LCMD](../../../tests/active_learning_v2/test_lcmd.py)、[Block-IVR](../../../tests/active_learning_v2/test_block_ivr.py)、[Gaussian EPIG](../../../tests/active_learning_v2/test_epig.py)、[EPIG 后验](../../../tests/active_learning_v2/test_epig_models.py)。正确的模拟矩阵测试支持公式和工程语义，不单独验证预测效能。
- 实证结果 [Gradient-IVR 机制](../qgeognn_v2_ivr_mechanism_audit/FINAL_REPORT.md)、[CW-IVR portfolio](../qgeognn_v2_row_cw_ivr_portfolio_b32/FINAL_REPORT.md)、[EPIG 资格](../epig_prediction_oriented_20261117/stage2_nested_calibration/STAGE2_RESULTS.md)、[EPIG v2](../epig_prediction_oriented_v2_20261117/RESULTS.md)、[4g 单因素](../4g_single_factor_response_20261123/REPORT.md)、[综合历史](../comprehensive_history_diagnostics_20261112/MASTER_REPORT.md)。

## 本轮 CUDA 调度修复

**A. 已确认 bug。** 新 RTX 3090 首次双 worker 调度时，NVML 实测两个 CUDA PID 都使用物理 GPU 0，尽管其中一个取得 GPU 1 的锁。环境变量在部分依赖初始化 CUDA 后再变更，导致了晚绑定。修正版在 worker 进程启动前给出物理 UUID，初始化后再用 PyTorch 的实际 UUID 对照共享锁。首个已启动窗口里主模型和评估协议一致，性能耗时单独标记为并发争用条件。后续调度从封存窗口边界重开。独立 GPU 资格和原 PureLLM 没有被修改。[硬件核验](HARDWARE_COMPATIBILITY.md)
