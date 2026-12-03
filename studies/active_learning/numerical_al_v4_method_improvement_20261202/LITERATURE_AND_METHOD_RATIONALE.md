# 文献依据与方法边界

| 原文 | 数学或实证内容 | 与柱色谱 V4 的关系 |
|---|---|---|
| Holzmüller、Zaverkin、Kästner、Steinwart，JMLR 24(164)，1–81（2023） | 用 base kernel、kernel transforms 和 batch selectors 组织回归主动学习。研究 sketched finite-width NTK，区分 MaxDist、LCMD、V-optimal 等选择目标。 | V3 的 full-network q50 CountSketch 与该框架同类。保留两个连续端点的共享坐标和本项目训练合同，改变逐行积分总体，另行比较平均覆盖和最大覆盖。[原文](https://jmlr.org/papers/v24/22-0937.html) · [全文](https://jmlr.org/papers/volume24/22-0937/22-0937.pdf) |
| Bickford Smith 等，AISTATS，PMLR 206，7331–7348（2023） | EPIG 对目标输入分布积分，计算查询响应与目标预测之间的期望互信息。目标分布与查询池可以分别定义。 | 借用区分 query pool 与 target population 的实验设计。V4 在局部线性后验上计算二次预测风险减量，沿用 V3 trace 型目标。[原文](https://proceedings.mlr.press/v206/bickfordsmith23a.html) · [全文](https://proceedings.mlr.press/v206/bickfordsmith23a/bickfordsmith23a.pdf) |
| Ash、Goel、Krishnamurthy、Kakade，NeurIPS 34（2021） | 作者以 *Gone Fishing: Neural Active Learning with Fisher Embeddings* 正式发表。BAIT 使用候选 Fisher 信息、训练信息和目标 Fisher 信息构造 trace 风险，使用低秩更新和 forward/backward 批优化。 | V4 用 (J^\top R^{-1}J) 构造双输出有效信息，目标权重是固定 (I/2)，批内仅用 B32 forward greedy。训练后重新计算 Jacobian。[原文](https://proceedings.neurips.cc/paper/2021/hash/4afe044911ed2c247005912512ace23b-Abstract.html) · [全文](https://arxiv.org/abs/2106.09675) |
| Tang、Sloman、Kaski，AISTATS，PMLR 300，3016–3024（2026） | R-IDeA 将 representativeness、informativeness 和误差 de-amplification 纳入 model misspecification 下的设计。 | 为区分分布选择与后验误差提供依据。Fixed-U0、FL 和共同残差尺度各自控制单个因素，保留对表征和噪声失配的检查。[原文](https://proceedings.mlr.press/v300/tang26d.html) |
| Webb 等，Nature Computational Science，2026-11-18，DOI 10.1038/s43588-026-01076-9 | 在 60 个化学和材料性质任务、约 100 种算法上比较数据获取，研究低数据区间的 cluster-based 选择。 | 为测量整体代表性提供经验动机。V4 使用处理过条件信息的逐实验 learned latent 和确定性 greedy 边际收益，沿用 row-level 开发验证作为检验。[正式论文](https://www.nature.com/articles/s43588-026-01076-9) · [作者代码](https://github.com/webbtheosim/data-efficient-regression) |
| Evbarunegbe、Wa、Taylor、Green，Journal of Chemical Information and Modeling 66(18)，11683–11699（2026） | ActiveFusion 比较学习式表示、固定化学表示与融合，对分子性质回归测试多种采集函数和划分。公开代码包含 GP surrogate 及面向分子性质的采集流程。 | 为融合互补性提供经验依据。V4 融合经正尺度归一化的两种 dissimilarity，含柱色谱实验条件，首选 alpha=0.75 与纯 latent FL 构成控制。[正式论文](https://doi.org/10.1021/acs.jcim.6c01708) · [作者代码](https://github.com/SAGE-Lab-UMass/ALBench) |

固定目标在后期是否产生真实收益、非单位残差尺度能否提高采集质量，以及化学覆盖与 latent 覆盖之间的交换是否改善 QGeoGNN 重训，均为本项目待检验的假设。对应证据分别来自冻结回放和预注册的同一物理卡配对重训。
