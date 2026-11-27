# 方法定义

一个采集单位是一个 4g 实验行，成批选 32 行。其 V1 和 V2 在封存后同时揭示。所有新臂每轮评价由单个 member 0 QGeoGNN 的最佳验证 checkpoint 给出。辅助集成成员只参与采集。采集参考总体固定为本轮全部 U，等权。在原始 mL 单位下，风险权重为 (1/(2s_e^2))，其中 (s_e) 是原 L333 的端点总体标准差。在标准化坐标下，权重矩阵为 (I_2/2)。

## LCMD 与梯度

历史 LCMD 的列为中心，簇质量为所属可选点的最近中心平方距离之和。历史选择器记录于原路径，新入口 `numerical_selectors.lcmd_tp_v2` 将最大值搜索限制在有剩余成员的簇内。保留本仓库普通非退化状态的中心顺序与点顺序 tie break。作者 BMDAL 参考实现对并列最大簇采用候选掩码，详见文献矩阵。

`gradients.extract_bank` 的行顺序通过 canonical index 校验。支持逐图 VJP、分块前向加逐标量反向、显式 batched VJP。GPU 按映射做 scatter 累加并分块回传。两端点在同一参数坐标投影，使用同一个 CountSketch 映射，因而可解释跨端点内积。梯度表示对照用相同原 Jacobian 做 raw 标准化、center/width 与 L333 标签输出白化。表示距离比较在变换后按输出拼接。历史 CW-LCMD 的映射和数值行为保留在原实现。

## Hybrid 与独立表示

- **QBC32** 使用 current-U 上 K 个成员各自两个 q50 的总体标准差，先除以各端点 L333 尺度，再取向量范数。纯排序稳定打破并列。历史 K=3 合同对照复用原函数。
- **Core-set32** 在当前主模型 128 维 latent 上，以全部 L 为固定初始中心，逐次加入离已有中心最远的 U 行。
- **Hybrid Top25%** 使用原始定义。确定性取 QBC 排序的前四分之一，保留原最小候选数量规则，再按上述 latent 几何选取。
- **全池秩和 Hybrid** 每一步以候选当前最近中心平方距离的中秩分位与全池固定 QBC 中秩分位等权相加。更新本轮已经选入的中心，持续在全池挑选。
- **固定化学表示** 结合半径 2 的 2048 位 Morgan/Tanimoto、六种分子描述符、EA 配比份额、样品体积、loading solvent 和 loading solvent 体积。比率实际使用配方中 EA 配比份额 (b/(a+b))。连续特征按当前 L 标准化。距离矩阵按当前 L+U 平均距离缩放，结构、描述符、条件等权。固定化学和主模型 latent 各自规范化后等权融合。多个成员的 latent 先单独算距离并规范化，再融合距离。

## 双输出 Gradient-IVR

每个实验行产生一个不可拆分的 V1/V2 观测块。设 \(s_e\) 为固定 L333 上端点的总体标准差，\(J_i\in\mathbb R^{2\times d}\) 为同一模型参数坐标中 \((q_{50,1}/s_1,q_{50,2}/s_2)\) 的 Jacobian。\(P_0\) 为参数先验精度，\(R\succ0\) 为同一行在标准化输出单位中的观测噪声，\(W\) 为目标损失矩阵，\(r_t\) 为固定参考行权重，\(\sum_t r_t=1\)。不同实验行的观测噪声彼此独立。

\[
C_L=\Big(P_0+\sum_{i\in L}J_i^\top R^{-1}J_i\Big)^{-1},\qquad
M_T=\sum_{t\in T}r_t J_t^\top WJ_t.
\]

\[
\mathcal R(C)=\operatorname{tr}(C M_T),\qquad
\Delta_i(C)=\operatorname{tr}\!\left[
   (R+J_i C J_i^\top)^{-1}\,J_i C M_T C J_i^\top
\right].
\]

\[
C\leftarrow C-CJ_i^\top (R+J_i C J_i^\top)^{-1}J_i C,\qquad
i\in\underset{j\in U\setminus S}{\arg\max}\ \Delta_j(C).
\]

标准化输出上固定 \(W=\operatorname{diag}(1/2,1/2)\)，对应正式 combined NRMSE 的平方。原始输出单位的等价矩阵是 \(\operatorname{diag}(1/(2s_1^2),1/(2s_2^2))\)。主协议参考总体为当前 U，每个采集批次内保持不变。固定 unit noise 为灵敏度基准，具有相关端点的 SPD 噪声可通过显式矩阵传入。两种噪声设定都需要真实残差或独立重复测量证据才能解释为物理噪声。

posterior.py 用 float64 Cholesky 分解和线性求解吸收 L 的信息，通过共同噪声白化和 Woodbury 逐行更新其余候选的投影。最终精度 Cholesky 直接重算检验累计误差。历史 unit_noise_block_ivr 直接调用冻结的 block_batch_ivr，保留参考能量规范化和可选前向/后向诊断。

## Ensemble QBC、IVR 和 Gaussian EPIG

成员 q50 在固定端点尺度上标准化。在同一候选行与端点内对 K 个成员预测中心化，将相应差值除以 \(\sqrt{K-1}\) 得到 \(F_i\in\mathbb R^{2\times K}\)。经验协方差的行块为 \(F_iF_j^\top\)，全局秩至多 \(K-1\)。成员分歧是认知不确定性的代理。对角加上预固定观测噪声 \(R\) 才得到假定观测模型的预测方差。成员各自的 q10–q90 宽度是另外的边际信号。

- 全池 QBC 用 \(\sqrt{\operatorname{tr}(WF_iF_i^\top)}\) 排序。本研究协方差使用 \(K-1\) 分母。冻结 Hybrid 原版使用 \(K\) 分母，同一 K 下两者仅差常数，因此排序等价。
- Ensemble-IVR 对同一经验后验用 \(F_i\) 代替 \(J_i\)、单位潜变量协方差作为当前状态，逐项条件化。已有成员已经用 L 训练。
- Gaussian EPIG 诊断等权平均随机目标参考行 \(t\) 与候选行 \(i\) 在同一后验下的两维高斯互信息。在 \(A_i=F_iF_i^\top+R,\ A_t=F_tF_t^\top+R_t\) 下，令 \(\rho_\ell\) 为 \(A_i^{-1/2}F_iF_t^\top A_t^{-1/2}\) 的奇异值，单对得分为 \(-\frac12\sum_\ell\log(1-\rho_\ell^2)\)。参考观测的噪声独立，同 ID 表示假想的第二次测量。冻结状态以分块计算的 singleton 排名取 Top32；EPIG 单项之和与条件化后的 IVR 风险分开报告。

## 冻结编码器 Bayesian Last Layer

在每个端点用相同的冻结 128 维 latent 和一个单独的截距。两个端点的参数块以独立先验建模，观测似然允许两个输出相关。用 L333 latent 质心中心化，用 L333 的均方根行范数除去共同尺度。先验均值零，精度默认单位阵，拟合仅见 L333 的两个已揭示端点。以设计块 \(H_i\) 表达

\[
P_L=P_0+\sum_{i\in L}H_i^\top R^{-1}H_i,\qquad
\bar\theta=P_L^{-1}\sum_{i\in L}H_i^\top R^{-1}y_i.
\]

输出单位和标准化方法与前两种后验一致。预测均值是独立线性头的 \(H_i\bar\theta\)，全网梯度风险近似的均值是主模型 q50，经验后验可以配成员均值或主模型 q50。因均值模型与协方差可能共同改变，诊断另保留以主模型 q50 为均值的经验协方差行。冻结的编码器已在完整 L333 受监督训练。

## EMCM-MSE 与 EMCM-Quantile

对单候选 \(i\) 的联合端点伪标签场景 \(y_i^{(m)}\) 计算输出损失导数 \(a_i^{(m)}\)，共同参数坐标梯度为 \(g_i^{(m)}=J_i^\top a_i^{(m)}\)。主打分是 \(M^{-1}\sum_m\lVert g_i^{(m)}\rVert_2\)，取固定 batch 大小的 stable top-k。额外保留 \(M^{-1}\sum_mg_i^{(m)}\) 及其范数，记录批内非零方向的平均带符号余弦和绝对余弦。成员 q50 联合向量只作为合法伪标签场景，其样本变异来自模型分歧。

- **EMCM-MSE** 在固定标准化 q50 坐标上计算 \(a_i^{(m)}=2W(q_{50,i}-y_i^{(m)})\)，使用对角端点权重。共享坐标使端点更新可以增强或抵消。期望范数保留不同场景的更新幅度，即使其平均方向接近零。
- **EMCM-Quantile** 使用训练尺度和未截断的 q10/q50/q90 及其 Jacobian。冻结 BN 统计量以定义单行代理。每端点训练损失为 \(\rho_{0.1}(y-q_{10})+(y-q_{50})^2+\rho_{0.9}(y-q_{90})+[q_{10}-q_{50}]_++[q_{50}-q_{90}]_+\)。Pinball 导数在 \(y>q\) 时为 \(-\tau\)，在 \(y<q\) 时为 \(1-\tau\)，相等时取 PyTorch maximum 的两支平均。违序惩罚在相等时取 PyTorch ReLU 的零导数。每个伪标签场景的 V1/V2 贡献等权合并。六输出系数已与仓库实际训练损失 autograd 逐行对照。
