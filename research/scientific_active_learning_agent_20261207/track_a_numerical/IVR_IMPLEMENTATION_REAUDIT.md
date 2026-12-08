# Gradient-IVR 实现复核

Current-U Gradient-IVR 将 QGeoGNN-V2 的 V1/V2 q50 Jacobian 在共享参数坐标中投影到固定 512 维 CountSketch，并分别除以原 L333 的端点总体标准差。初始精度矩阵为 \(I+J_L^\top J_L\)，新增一行用单位双端点观测噪声更新精度。目标矩阵是整个本轮 U 双端点等权的二阶矩，B32 中保持参考集合，并逐步更新条件增益。代码在整批结束后用新的直接精度解核对 Woodbury 累加结果。有序 L/U、源 checkpoint 和选择文件均有哈希绑定。12 个既有梯度几何测试通过。[V4 当前入口](../../../studies/active_learning/numerical_al_v4_method_improvement_20261202/ivr.py) · [精度与条件更新](../../../studies/active_learning/numerical_al_v2_20261127/posterior.py)

预测器对 V1/V2 各输出 q10、q50、q90。分子的几何图、池化表示及条件残差对六输出共享。条件包含洗脱剂描述符、上样溶剂、密度乘以样品体积和上样溶剂体积。原始 mL 训练损失为两端点独立的 q50 MSE、q10/q90 pinball 损失与两项 quantile crossing 惩罚之和。Adam 的学习率为 0.001，weight decay 为零，没有学习率调度。每 epoch 按固定训练 RNG 排序、batch size 2048、至多 1000 epoch。416 行验证的固定尺度 NRMSE 决定最佳 checkpoint，patience 为 100。正式 full retrain 每轮使用相同 seed 的原始初始化。[模型](../../../src/qgeognn_al/models/qgeognn_v2.py) · [训练](../../../src/qgeognn_al/training/predictor.py) · [冻结合同](../../../src/qgeognn_al/active_learning_v2/benchmark_protocol.py)

单位高斯后验解释的是冻结 q50 特征上的期望风险减量。它没有建模多分位数占用共享参数、训练模式下的状态变化、Adam 动态、checkpoint 选择或完整重训跨过的局部区域。此前 20 个唯一 L333 B32 的真实重训更新中，零更新全部优于用真实 B32 残差做线性条件化。当前补充审计发现，有限差分与 Jacobian 方向一致，原 512 维投影在两个有限检查样本台账中对确切同代理目标的后悔值小于 0.1%。迄今优先解释为代理对训练过程的失配，以及后验尺度和方向不足。[既有失配证据](../../model_misspecification_scientific_al_20261207/phase1_proxy_reliability/LINEARIZATION_AUDIT.md) · [补充梯度审计](GRADIENT_REPRESENTATION_REPORT.md)

图网络的 GIN 内有 BatchNorm。用固定参数和同一批旧 L，加入已执行 B32 的 X 会改变训练模式下旧行的 q50。归一化端点 RMS 变化在 L333 为 0.208/0.207，在历史 L525 为 0.090/0.071。评估模式的两次前向在旧行上逐项相同。这验证了新增数据可以在第一步参数更新之前改变训练中的函数及损失。两个状态的实测差异用于说明可检验的机制，其在完整重训中的贡献仍由同状态实验估计。[BatchNorm 测量](batchnorm_context_audit.json) · [复现入口](batchnorm_audit.py)
