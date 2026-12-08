# Training-aware 数值采集

**相对精度敏感性。** 保持标准化 q50 Jacobian 和当前 U 目标分布，比较相同单位观测噪声下 \(\Lambda=\lambda I+J_L^\top J_L\)，\(\lambda\in\{0.25,1,4\}\)。这是数据与先验信息的相对权重，改变了精度矩阵中两项的比例。校准时须从合法历史标签与选前预测构建跨轮验证数据，分别评价边际概率覆盖、跨行条件化和实际学习收益。

**多分位数损失梯度。** 计算每行六个原始分位数输出的共享坐标 Jacobian。对端点 \(e\)，取其三个选前分位数的最大值和最小值作为两个人工响应场景。定义 \(G_{i,e}=[\nabla_\theta\ell_e(y_{i,e}^{hi},f_i)-\nabla_\theta\ell_e(y_{i,e}^{lo},f_i)]/2\)。真实损失 \(\ell\) 包含原 q50 MSE、pinball 与 crossing，两个标签场景相减时标签无关的 crossing 梯度抵消。已标注 L 的真实训练损失梯度用于估计每一共享投影坐标的二阶矩 \(m_j\)。取 \(\widetilde m\) 为正坐标的中位数，\(D_j=\mathrm{clip}(\sqrt{\widetilde m/(m_j+0.1\widetilde m)},0.25,4)\)。信息块使用 \(G_{i,e}D^{1/2}\) 并除以 L 上共同 RMS，参考块使用经固定 L333 端点尺度归一化的 q50 Jacobian 乘以 \(D^{1/2}\)。在这些矩阵上复用现有的双端点、单位噪声 batch IVR。[选点实现](training_aware.py)

场景只描述预测分位数内的可观察训练梯度变化。L 的静态二阶矩提供一个可复现的预条件近似。小规模筛选先核对实现分位数损失对输出的导数，含分位数相等、标签相等及 crossing 的例子与真实 Torch 自动微分完全相符。两个真实首批重训得到相反方向的收益，后续须以跨种子、相同起源的连续训练检验稳定性。[筛选与原始结果](method_screen_results.json) · [两个真实首批](NUMERICAL_METHOD_BENCHMARK.md)

**对比响应。** 严格已观测条件对可构造响应残差和差值核 \(J(x_b)-J(x_a)\)，随后决定目标真值追踪是否值得在 B32 内增加 pair block。原 L333 与 IVR 自有 L525 未找到合格纠偏批次，先保留原物理匹配合同。新增跨分子、跨条件支持确立之前，继续把低代理方差和大响应误差作为诊断。[物理支持](../../model_misspecification_scientific_al_20261207/phase2_model_blind_spots/MODEL_BLIND_SPOT_REPORT.md)
