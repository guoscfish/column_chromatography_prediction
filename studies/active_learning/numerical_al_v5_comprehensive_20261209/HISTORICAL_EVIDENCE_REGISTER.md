# 历史证据登记

| 来源 | 主要证据 | 使用范围 |
| --- | --- | --- |
| [V2 数值实验](../numerical_al_v2_20261127/) | 精确冻结 B32 重训、梯度几何、概率校准、真实性预算与 K3/K5/K10 冻结委员会。 | 同状态分析使用同源 checkpoint 和成对重训。历史 NLL 资格标注开发集曾用于 checkpoint 选择。 |
| [V3 正式长程](../numerical_al_v3_long_horizon_20261129/) | Current-U、Hybrid K3、Core-set 等五 seed 至 L1005，已有符合封存条件的延长轨迹。 | 沿原始回执链验证状态，实际长程比较核对代码、标签、设备与指标。 |
| [V4 方法改进](../numerical_al_v4_method_improvement_20261202/) | Fixed-U0 和 FL 窗口、Fusion 离线几何、Residual IVR 的 latent ridge 筛查。 | 可用于代码校验、机制诊断和部分匹配窗口，单独注明实际发生分叉的预算。 |
| [EPIG 第二版](../epig_prediction_oriented_v2_20261117/) | 分组预测风险和独立端点近似实现。 | 解释后验近似与采集目标，不能直接替代本轮增量重训。 |
| [12 月 5 日及 6 日夜间研究](../../../research/llm_numerical_overnight_20261205/) | 历史 A0、B32 同状态替代、阶段候选及真实重训。 | 只读取已封存的研究工件。 |
| [训练动力学 V5](../../../research/numerical_al_v5_training_dynamics_20261208/) | q50 轨迹代理、严格配对短窗及有限候选收益。 | 各冻结菜单独立分析。短窗效果不跨窗口归因。 |

每个来源通过 [Task E 历史重算](recompute_historical_utility.py) 或相应任务重放分支追踪。具备开发集预测与合法标签支持的记录可评估真实重训增量；无对应拟合回执的批次只保留代理数据；不同轨迹的曲线存在策略和历史支持共同变化。
