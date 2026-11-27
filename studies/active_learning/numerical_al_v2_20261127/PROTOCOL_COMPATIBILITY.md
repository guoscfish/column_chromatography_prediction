# CUDA 协议与历史对照兼容性

## 可复用的控制轨迹

归档校验覆盖 Random32、Hybrid32、CW-LCMD32 各五条轨迹的 15 个压缩包、555 个轮次、540 批选择及购标记录。每个 seed 三臂的有序 L333、U2997、验证及测试 ID、目标尺度、输入 scaler、训练和初始化合同、L333 checkpoint 文件摘要与 tensor-state hash 均相同。fit 合同 hash 包括方法名，因此三臂的 fit 合同名义摘要本来就不同。用 L333 之后的共同初始化推断权重相同是不成立的，各臂的训练集已发生分叉。CUDA 验证基准的来源、checkpoint 和状态摘要见 [anchor_bindings.csv](historical_cuda/anchor_bindings.csv) 和 [audit_receipt.json](historical_cuda/audit_receipt.json)。

| 项目 | 已核对的正式 CUDA 合同 |
| --- | --- |
| 数据与预算 | 4,163 个 4g canon row；每 seed outer train 3,330，validation 416，test 417，L333＋U2997。预算指主动训练标签，不含固定验证集。36 次增量、每批 32、终点 L1485。 |
| 初始化、训练 | 同 seed 所有主模型从 seed＋2,000,003 重新初始化。训练 RNG seed＋3,000,017，每 epoch 的 NumPy 排列独立可复算。Adam，lr 0.001，weight decay 0；batch 2048，正式范围每 epoch 一个训练 batch。最多 1,000 epoch，严格最小 Validation NRMSE，连续 100 个 epoch 未改善早停。全归档最佳 epoch、分指标与停止长度逐点复核。 |
| 模型与设备 | QGeoGNN-V2，458,952 参数、六输出、原始物理尺度训练；每端点 q10 和 q90 pinball、q50 MSE、两项 quantile crossing ReLU。CUDA 12.8、PyTorch 2.10.0+cu128、PyG 2.7.0、RTX 3090、FP32 IEEE 与 deterministic algorithms，CUBLAS workspace `:4096:8`。 |
| 预处理 | 描述符及洗脱剂 min/max、上样量和上样溶剂体积范围仅从 outer-train X 拟合，U 的合法协变量参与该拟合。目标尺度使用 L333 的 V1/V2 总体标准差（ddof=0）。验证和测试标签均不进入 scaler，新增 U 标签不回写尺度。此处旧字段 `u0_rows_used_for_scaling=0` 的解释需要同读 `covariate_fit_role=outer_train_X_only` 与 `target_scale_fit_role=l0_labels_only`，避免误说 U 的 X 未参与。 |
| 主模型和委员会 | 三臂的下游指标均从独立成员 0 checkpoint 获得。Hybrid 每个采集轮另拟合两个成员来估计分歧，只用成员 0 的 128 维 latent 做距离。委员会平均预测不参与下游主指标。 |
| 测试门禁 | fit / acquisition 的测试标签读取数均为零；主模型每轮可对 test X 做预测，图 y 为零哨兵。正式历史后处理在 15 条轨迹及 test-X 预测全部封存后，按 seed 与 arm 共 15 次读取 test y。 |

保存的上述 60 个 L333–L429 验证点可作为 Stage A 同合同历史基准。若新任务使用重新训练的初始模型、不同的混合精度/确定性、不同的 split、不同的主损失或评估规则，应重新核对兼容性后才能合并配对。Stage B 从 Random L813 状态分叉，已有 Hybrid/CW 长轨迹恰在同预算却是自己的状态，不能用来替代新的中期控制分支。Random 的 L525/L813/L1005 均有冻结的合同与 ID。普通本地 CUDA 压缩包只保留 L1485 权重字节，中间权重必须核对从 GPFS 收回的 checkpoint 文件及 state hash。

## 误差定义和历史比较

正式 combined NRMSE 为 `sqrt((RMSE_V1²/σ_V1² + RMSE_V2²/σ_V2²)/2)`，两 σ 固定来自该 seed 的 L333。平方风险在物理 mL 坐标用目标矩阵 `diag(1/(2σ_V1²),1/(2σ_V2²))`，已标准化的输出用 `I/2`。仓库旧 E4 的 `src/qgeognn_al/metrics.py::regression_metric_row` 使用两个 endpoint normalized RMSE 的算术平均，和 `src/qgeognn_al/evaluation/point.py::point_metrics` 的二次平均不可直接合用。历史综合 R² 和 MAE 为两个端点的算术平均。V1/V2 RMSE、MAE 为 mL，R² 无量纲。

历史 CUDA 和 11-12 核心 Row 比较都以 B32 网格的原始非单调 NRMSE 计算梯形 AULC，normalized AULC 再除预算跨度。完整曲线、短窗及中期分支应分别积分。固定误差阈值须给出同 seed/同分割及来源，未达到为右删失；旧 CUDA 报告使用各 seed Random L1485 值作为历史阈值。CUDA 和 CPU 名义训练超参数一致不足以合并，CPU 检查点、顺序轨迹及硬件各有差异。历史 Mac L1005 续跑的三臂有各自不同 L1005 状态；该路线只能描述各自延续效果。详见 [旧 CUDA 部署说明](../../../reports/eit_cuda_three_methods_20261124/REPORT.md)、[旧 CPU 协议核查](../comprehensive_history_diagnostics_20261112/PROTOCOL_AND_FAIRNESS_AUDIT.md)与[方法清单](HISTORICAL_METHOD_INVENTORY.csv)。

## 部署文件与暴露边界

发布记录的 Git HEAD 为 `b6b03b9eb62ebc75b7e60a10fbe078492d7efd92`，Git HEAD 并不能代表远端文件的完整内容。source receipt 中 186 个文件有 176 个与已获取的 `origin/main` 对应字节一致，10 个在 main 上缺失。原始本地工作树补得其中 9 个匹配文件，包括 CUDA 主入口、CW adapter 和 CUDA 环境适配模块；队列脚本 `scripts/studies/queue_qgeognn_cuda.py` 的本地版本摘要不同。15 个正式 run 的 source map 与存档 source receipt 全部匹配，按设定去除各 seed 专属 split 文件与 CW 专属 adapter 后相同。队列脚本差异不进入该 run 的拟合 source map，调度脚本本身不能以该份本地字节声称完整复现。详见 [source_receipt_comparison.csv](historical_cuda/source_receipt_comparison.csv)。

五个历史 test 分割共出现 2,085 次 seed×row 测试角色，跨 seed 去重为 1,736 个 row。分割跨 seed 重叠，这些 row 中 623 个在至少另一个 seed 的 validation 出现、509 个在至少另一个 seed 的 L333 出现。上述是角色集合的交集，不涉及读取目标值。历史 CPU 发布另有已公开测试指标，11-12 综合审计也登记了一次历史误触及目标数据的事件，范围和当次用途由原报告保留。当前筛查使用验证开发证据，历史 test 不能重新承担独立确认。新划分应预冻结并核查跨运行的行、分子及标签暴露，或使用另一套未参与选择的数据。归档核查只读取验证和合同，未读取测试真值。
