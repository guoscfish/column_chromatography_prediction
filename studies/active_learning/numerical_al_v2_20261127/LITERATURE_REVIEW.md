# 数值主动学习文献核查

证据核对日期为 2026-11-27。方法、预算和结论以论文正文、附录和作者代码为依据。原作者代码用于核对算法定义，本文献审计未重跑原论文基准。项目迁移是独立的实验假设，见 [论文与实现矩阵](PAPER_TO_IMPLEMENTATION_MATRIX.md)。

## 指定文献

### 1. A Framework and Benchmark for Deep Batch Active Learning for Regression

David Holzmüller、Viktor Zaverkin、Johannes Kästner、Ingo Steinwart，JMLR 24(164), 2023。§4.2.3、§5.2.8、附录 D/E 和作者实现提供核对依据。在 LCMD-TP 中，当前中心集合 $C$ 从有标签输入开始。把剩余行 $i$ 分配给最近中心 $c(i)$，按 $s_c=\sum_{i:c(i)=c}d_k(i,c)^2$ 选簇，再从该簇选最远行。平方距离来自核 $d_k^2(i,j)=k_{ii}+k_{jj}-2k_{ij}$。论文报告的 Grad→Sketch(512) 采用一般特征的正态随机映射以及对层梯度乘积核的节省计算处理（式 12、16、17）。对显式梯度用哈希桶和符号作 CountSketch 属于项目近似。附录 D.1 对重复选择提供随机补齐，D.9 将 LCMD 写成可迭代过程。作者实际代码将簇质量映射回候选行，在所有并列最高质量簇中选最远的未选行。剩余行均零距离时，仓库 V2 的确定性未选行回退是一个明确的并列约定。 [正式全文与附录](https://jmlr.org/papers/volume24/22-0937/22-0937.pdf) · [作者选择器代码](https://github.com/dholzmueller/bmdal_reg/blob/main/bmdal_reg/bmdal/selection.py) · [作者 sketch 源文件](https://github.com/dholzmueller/bmdal_reg/blob/main/bmdal_reg/bmdal/feature_maps.py)

论文使用 15 个大规模表格回归数据、两层各 512 隐节点的全连接网络、L256＋16×B256、20 个拆分/初始化种子，另在总预算 4,352 下比较 B64 至 B4096。RMSE 是主要指标，基线含 Random、Core-Set、BAIT、Gaussian regression 适配的 BALD/BatchBALD、ACS-FW 及 BADGE。模型以标量回归为主，且正式比较去除了需要多模型拟合的采集方法。QGeoGNN 的双端点、中心/宽度、CountSketch 与 B32 都需单独验证。可重现其 LCMD 规则和小规模数值行为，迁移问题是完整梯度的几何信息能否优于末层或固定结构几何，及 sketch 在方差下降目标上保留多少收益。 [期刊正文 §6、附录 E](https://jmlr.org/papers/volume24/22-0937/22-0937.pdf)

### 2. Gone Fishing: Neural Active Learning with Fisher Embeddings

Jordan T. Ash、Surbhi Goel、Akshay Krishnamurthy、Sham Kakade，NeurIPS 2021。BAIT 优化 Fisher 加权迹。正则化后为 $\operatorname{tr}[(\lambda I+\sum_{i\in L\cup B}I_i)^{-1} I_{\rm ref}]$，典型参考为池 Fisher。原算法向前选 $2B$ 再向后删除 $B$。§5、附录 A.3/A.4 在共同同方差噪声、多输出独立末层参数以及匹配 Fisher 风险下给出 $I(x)=(hh^\top)\otimes\Sigma^{-1}$，噪声因子在相应迹中抵消，退化为末层嵌入的秩一更新。这里双输出在早期网络层共享参数，目标为独立端点 MSE 权重，通常没有这种抵消。关联是 A-optimal 迹和 Woodbury 更新，项目的 Multi-output Gradient-IVR 用自身的风险矩阵、噪声和参考集。 [正文](https://proceedings.neurips.cc/paper/2021/file/4afe044911ed2c247005912512ace23b-Paper.pdf) · [作者附录 A–C](https://arxiv.org/html/2106.09675v2) · [会议补充包](https://proceedings.neurips.cc/paper_files/paper/2021/file/4afe044911ed2c247005912512ace23b-Supplemental.zip) · [Ash 的 BAIT 分类源文件](https://github.com/JordanAsh/badge/blob/master/query_strategies/bait_sampling.py) · [Holzmüller 作者组的标量回归 BAIT 实现](https://github.com/dholzmueller/bmdal_reg)

论文覆盖图像分类、Bayesian 线性回归模拟、ResNet-18 年鉴年份回归、Austin 气象线性回归及基于 MNIST/SVHN one-hot 的平方损失回归，重复 5 个种子。图像年份回归用 B100，气象降雨量回归用 B10，图像分类另比较 B10、B100、B1000。基线包括随机、Core-Set、BADGE 和分类不确定性策略，部分分类基线不进入回归。作者公开的分类实现可核对 2B 向前选择、低秩迹计算和后退剪枝。会议另提供 ZIP，尚未核对其中是否含专用回归代码。项目可低成本比较前向贪心与 BAIT-style 后退的同状态风险和成本，只有稳定增益才需要增加该过程。 [会议记录](https://proceedings.neurips.cc/paper/2021/hash/4afe044911ed2c247005912512ace23b-Abstract.html)

### 3. Loss-Driven Bayesian Active Learning

Zhuoyue Huang、Freddie Bickford Smith、Tom Rainforth，AISTATS 2026，PMLR 300, 5140–5148。选择设计 $x$ 最大化 $h_\ell(p)-\mathbb E_{y\mid x}[h_\ell(p_{\mid x,y})]$，其中 $h_\ell(q)=\inf_a\mathbb E_q\ell(Z,a)$。有参考输入时还需对其分布积分。对 $\ell=w(Z)(Z-a)^2$，令 $q_w\propto wq$、$\bar w=\mathbb E_qw$，则 $h_\ell(q)=\bar w\operatorname{Var}_{q_w}(Z)$。论文的 EVR_w 比较前后两个相应加权分布。项目的固定端点权重是向量二次损失中的常数矩阵 $W$，所以对同一后验用 `tr(W ΔCov)` 可直接得到目标下降。采用 $w(y)=\exp(-y)$ 会改变实际效用及 Bayes 决策。 [正式发表](https://proceedings.mlr.press/v300/huang26b.html) · [正式全文 §3–5、附录 C–F](https://raw.githubusercontent.com/mlresearch/v300/main/assets/huang26b/huang26b.pdf) · [作者 acquisition 源文件](https://raw.githubusercontent.com/Zhuoyue-Huang/loss-driven-bayesian-active-learning/main/acquisition/strategies.py)

一维合成 GP 从 3 个标注开始、依次采 25 个。UCI Slump、Yacht、Estate GP 各从 10 个标签依次采 20 个，比较随机、EVR 和 weighted EVR，Estate 另有 LINEX 对比。Vehicle、Landsat、Vowel 分类实验用 1,000 树的随机森林、每类 5 个初始标签、追加 100 个标签，并比较随机、EPIG 和 weighted EPIG。论文证据适用于模型假设和相应决策损失。项目改编要检验固定端点风险相较同后验 QBC、EPIG 是否实际降低正式单模型短窗 AULC，同时用纯 unit-noise block IVR 检查噪声和风险权重带来的变化。 [作者全文与附录](https://arxiv.org/html/2604.11995v1) · [作者实验入口](https://github.com/Zhuoyue-Huang/loss-driven-bayesian-active-learning/tree/main/experiments)

### 4. Richer Bayesian Last Layers with Subsampled NTK Features

Sergio Calvo Ordoñez、Jonathan Plenk、Richard Bergna、Alvaro Cartea、Yarin Gal、José Miguel Hernández-Lobato、Kamil Ciosek，ICML 2026，PMLR 306, 10939–10961。此论文提供后验构造。固定 MAP 均值，令训练集的末层、前层 Jacobian 特征矩阵分别为 $F_r,F_m$，解最小二乘 $A=F_m^\top F_r(F_r^\top F_r)^{-1}$。在末层特征空间修改先验度量为 $I+A^\top A=LL^\top$，特征变为 $F_rL$，Gaussian 更新后产生类似 BLL 计算规模的协方差。作者分析全秩与均匀 subsampling 对投影和后验的影响，给出相同假设下协方差相对普通 BLL 的半正定增量。只引入一个梯度 bank 或拼接 latent 与梯度不会实现这个投影。 [正式发表](https://proceedings.mlr.press/v306/calvo-ordonez26a.html) · [正式全文 §3、附录 A–D](https://raw.githubusercontent.com/mlresearch/v306/main/assets/calvo-ordonez26a/calvo-ordonez26a.pdf)

五个 UCI 回归任务采用标量两隐藏层宽 50 的 ReLU MLP、20 个种子和 Gaussian NLL，展示使用 40% 子样本的变体。另有 Wheel Bandit、图像分类及图像/表格 OOD，基线含普通 BLL、VBLL、MC-dropout、SWAG、Bayes-by-Backprop、ensemble、GP。这里的 40% 是后验近似预算，论文没有报告 QGeoGNN B32 顺序轨迹。公开检索未定位可归属作者的代码。**决策为暂缓 Rich-BLL 精确迁移**。先独立检验项目实际末层和完整 Jacobian 相对于 ensemble 的条件预测及 NLL。只有在合法 L 内覆盖、末层对应关系、投影秩与同尺度误差都可检验时，才值得实现带版本的双端点派生方法。更大的方差只是一条模型内结论。 [正式发表](https://proceedings.mlr.press/v306/calvo-ordonez26a.html) · [作者全文](https://arxiv.org/html/2602.01279v1)

### 5. Enhancing Deep Batch Active Learning for Regression with Imperfect Data Guided Selection

Yinjie Min、Furong Xu、Xinyao Li、Changliang Zou、Yongdao Zhou，NeurIPS 2025。AGBAL 用额外带标注、可有分布偏移的数据拟合 $\widehat{\phi}_2(x)\approx\mathbb E[\partial_f\ell(Y,f(x))\mid X=x]$。对辅助样本以 $\widehat r(x,y)\approx p_{\rm target}(x,y)/p_{\rm aux}(x,y)$ 加权平方偏差来训练 $\widehat{\phi}_2$。再用 $\widehat{\phi}_2(x)\nabla_\theta f(x)$ 的内积替代梯度核，交给 LCMD、MaxDet、BAIT 等批选择器。平方损失时它估计有符号条件平均残差，区别于 EMCM 的平均梯度范数。分布支撑重叠和密度比质量决定适用性。 [正式全文及附录，式 2–3、Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/cbae8efcc23a0cb6d15a20f245514020-Paper-Conference.pdf) · [作者代码](https://github.com/OswinMin/AGBAL)

两组合成数据和 BIO、BIKE、DIAMOND、CT、STOCK 五个公共表格集，使用 BMDAL 的多种选择器、随机对照、MSE/AUC。正文对照从 L200 开始、15×B200、U9000，使用 1,000 条辅助标签和 20 次重复。附录改变噪声和辅助数据量。论文使用额外数据可用性，其与目标数据的差异是实验轴。现有 4g U 的回顾性真值无权提供辅助标签。只有存在独立获准的低保真实验且能估计有效样本量与偏移时，才值得适配。可检验的假设是辅助残差改进梯度重要性排序，即使主要 QGeoGNN 拟合合同继续使用标准 L。 [正文 §3、附录 A.6–A.8](https://proceedings.neurips.cc/paper_files/paper/2025/file/cbae8efcc23a0cb6d15a20f245514020-Paper-Conference.pdf)

### 6. ActiveFusion: Fused Representations Improve Active Learning for Molecular Property Prediction

Nelson Evbarunegbe、Shiyun Wa、Luke Taylor、Anna G. Green，JCIM 66(18), 2026。融合公式为 $z_i=[h_i,\mathrm{minmax}(v_i)]$，在当前 L 拟合 PCA（最多 50 维），用 RBF＋white-noise GP surrogate，训练数据扩张时从头更新学习型表示。策略含按有利预测均值贪心，EI $=(\mu-f^*)\Phi(z)+\sigma\varphi(z)$，Gaussian 预测熵 $\frac12\log(2\pi e\sigma^2)$，按 $1-\max_{j\in L}\mathrm{Tan}(i,j)$ 取 top-k 的固定指纹多样性及均匀随机。论文的 diversity 分数以固定 L 为参照，项目 Core-set 每接纳一行即更新中心。在 ESOL、FreeSolv、Lipo 和 permeability 上用固定分子批，正式正文从约 20% 训练分子开始，按剩余数除以 10 并下取整，采集 10 批。表 2 的 ESOL、FreeSolv、Lipo、permeability 分别为 B57、B29、B215、B91。作者仓库另有 L200、15×B50 的演示命令。期刊正文及其公开 supporting information 索引可以核对实验设计，补充 PDF 未完整独立核对。评价包含 scaffold-held-out RMSE/R² 与化学空间、目标检索。作者报告四任务平均最终 R² 为融合 0.71、Chemprop 0.67、RDKit 0.54。ESOL 的最大 R² 则为单用 RDKit 0.83、融合 0.82。 [期刊记录](https://doi.org/10.1021/acs.jcim.6c01708) · [作者托管期刊全文，式 2–10](https://sage.cs.umass.edu/publication/evbarunegbe_activefusion/evbarunegbe_activefusion.pdf) · [作者训练入口](https://github.com/SAGE-Lab-UMass/ALBench/blob/main/script/train.py)

仓库早已有结构、条件、GNN 与部分融合 GP 比较。值得迁移的是在同一 QGeoGNN checkpoint 和同一合法候选池上横向比较固定结构/条件、latent 和等权归一化核融合，测量新分子覆盖、严格条件配对和目标风险。该论文结果来自分子级单性质预测，4g 实验行可以共享分子，也会改变 PE/EA、样品体积、溶剂及溶剂体积。采集表示和主模型输入两者需要逐字段核对。 [方法与数据边界](https://sage.cs.umass.edu/publication/evbarunegbe_activefusion/evbarunegbe_activefusion.pdf)

### 7. Weighted Conformalized Quantile Regression for Active Learning

Niclas Ståhl、Cecilia Sönströd、Ulf Johansson，COPA 2026，PMLR 329, 294–311。California Housing 的保留测试集为 10,000 行，四隐藏层 ANN 用 pinball 学习 q05、q50、q95，比较 100×B25 的 Random、Highest、Lowest 和 Weighted。式 4 用经过校准的随机森林类别概率估计权重比例 $f(x)/(1-f(x))$，对当前 L 用 weighted CV+ 的交叉验证 nonconformity scores 校准。以 $w_i=\hat q_{.95}(x_i)-\hat q_{.05}(x_i)+2Q(x_i)$ 表示论文的校准宽度记法，式 5 抽样概率为 $w_i^2/\sum_j w_j^2$，另有按宽度贪心的对照。附录 A 对照 CoPAL，其校准集固定，训练使用标量 MSE 网络。理论覆盖依赖采样和已知似然比条件，作者将拟合密度比后的覆盖报告为经验结果。区间宽度同时受不可约误差和模型拟合影响。项目优先用预留的合法开发数据做覆盖诊断，并显式记录区间宽度在误差/预测大小之外的增量价值。公开代码未定位。 [正式发表](https://proceedings.mlr.press/v329/stahl26a.html) · [会议全文](https://raw.githubusercontent.com/mlresearch/v329/main/assets/stahl26a/stahl26a.pdf)

### 8. Batch Mode Active Learning for Regression With Expected Model Change

Wenbin Cai、Muhan Zhang、Ya Zhang，IEEE TNNLS 28(7), 1668–1681, 2017。在线发表于 2016 年。原线性模型 $f_\theta(x)$ 用 bootstrap 回归模型预测 $y_m$，以 $\frac1K\sum_m\|(f_\theta(x)-y_m)x\|_2$ 近似预计的一步参数改变量。GBDT 用由基树输出组成的特征替代 $x$。论文区分 naive top-k 和模拟顺序 SGD、重估批内分值的 B-EMCM。八个 UCI/StatLib 数据使用线性回归与 GBDT、10 轮、每轮标注全数据的 3%、bootstrap $K=4$，对照 P-ALICE、P-FV、QBC、Greedy、Random。可计算的 QGeoGNN 版本需要用同一行两个响应、实际 checkpoint Jacobian 和合法 pseudo-label。其 MSE 与 pinball 变体都属于项目派生。均值梯度范数会因相抵而低估期望梯度范数。未查到可归属作者的独立公开实现。 [正式 DOI](https://doi.org/10.1109/TNNLS.2016.2542184) · [作者托管全文，式 12、18，Algorithm 1–4](https://muhanzhang.github.io/papers/TNNLS_2016.pdf)

### 9. Active Learning for Regression Using Greedy Sampling

Dongrui Wu、Chin-Teng Lin、Jian Huang，Information Sciences 474, 90–105, 2019。GSx 最大化 $\min_{j\in L}\|x_i-x_j\|$。GSy 最大化 $\min_{j\in L}|\hat y_i-y_j|$。iGS 最大化 $\min_{j\in L}(\|x_i-x_j\|\,|\hat y_i-y_j|)$，这里必须对每个同一已知行先取乘积再最小化。原方法用 GSx 初始化再每次揭示一条。岭回归在 12 个 UCI/StatLib 数据集和 15 位 EEG 驾驶人上测试，预算约 20% 并截到 20–60 条、100 次重复，以随机、QBC、EMCM 等为对照。部分指标在整个池上把已测标签当作精确预测，不能直接与固定验证集误差合并。项目 latent Core-set 检验输入几何。B32 iGS 需要预定义批内虚拟响应并额外引入近似，本轮先完成核心组成消融。 [期刊记录](https://www.sciencedirect.com/science/article/pii/S0020025518307680) · [机构托管全文](https://lab.bciml.cn/wp-content/uploads/2020/08/Active-learning-for-regression-using-greedy-sampling.pdf) · [作者 MATLAB 代码](https://github.com/drwuHUST/iGS)

### 10. EPIG 与 Transductive Active Learning

Freddie Bickford Smith、Andreas Kirsch、Sebastian Farquhar、Yarin Gal、Adam Foster、Tom Rainforth，AISTATS 2023。EPIG 按目标输入分布平均 $I(Y_x;Y_r\mid x,r,D)$。原论文附录 D/E 给出 categorical 共同模型采样和 Gaussian 闭式解。正定 Gaussian 双输出下，一对行的 MI 是 $\frac12[\log|V_r|-\log|V_r-C_{rx}V_x^{-1}C_{xr}|]$。$V_r$ 要按目标是潜在函数还是另一带噪观测明确采用不同对角块。原论文实证主要是单步分类，含合成数据、Magic/Satellite/Vowels 的随机森林与神经网络及三种 MNIST 设置，比较 Random、BALD 等，预算随数据集变化。表格实验用每类两个初始样本和按标签数记录的逐步曲线，未验证层析双响应的 B32 批。 [正式全文及附录 D/E/G](https://proceedings.mlr.press/v206/bickfordsmith23a/bickfordsmith23a.pdf) · [作者采集入口](https://github.com/fbickfordsmith/epig/blob/main/main.py)

Jonas Hübotter、Bhavya Sukhija、Lenart Treven、Yarden As、Andreas Krause，NeurIPS 2024。$S$ 为可采样域、$A$ 为预测域。ITL 最大化与整个参考向量 $f_A$ 的联合 MI，VTL 最小化 `tr Var(f_A | D,Y_x)`。MM-ITL 先算每个目标输入的 MI 后求和，与 EPIG 接近。在已知 GP 核与合适噪声下有闭式。收敛保证还涉及论文假设的次模性或相应替代条件。作者用 GP 合成任务、MNIST CNN 与 CIFAR-100 EfficientNet-B0 微调以及安全 BO（含仿真控制）比较相似度、随机/不确定性和各安全探索策略。图像实验为 B1 或 B10、10 个种子。项目只比较共享后验上的平均行级 EPIG、风险加权 VTL/IVR 和 QBC。项目经验协方差、分区和非线性重训需要实测。 [正式正文及附录 C–F、K](https://proceedings.neurips.cc/paper_files/paper/2024/file/e17fe6fe9990fffb637b42c98c005515-Paper-Conference.pdf) · [作者代码](https://github.com/jonhue/transductive-active-learning)

## 2024–2026 的补充证据

| 原始研究 | 方法与实证 | 项目决定 |
| --- | --- | --- |
| Bickford Smith、Foster、Rainforth，*Making Better Use of Unlabelled Data in Bayesian Active Learning*，AISTATS 2024 | 实验比较预训练特征与半监督在 Bayesian AL 中利用无标签输入的效果，关注表征变化如何影响 EPIG/BALD。分类任务使用按标注预算计的学习曲线。作者 EPIG 仓库含对应代码。 | 冻结当前 QGeoGNN，优先比较已有特征。半监督改造会改变下游训练合同，暂不迁移。 [正式全文](https://proceedings.mlr.press/v238/bickford-smith24a/bickford-smith24a.pdf) · [作者代码](https://github.com/fbickfordsmith/epig) |
| Bickford Smith、Kossen、Trollope、Van Der Wilk、Foster、Rainforth，*Rethinking Aleatoric and Epistemic Uncertainty*，ICML 2025 | 以学习问题、模型和评价损失阐明数据散布、模型推断与损失间的关系。没有新的 B32 采集预算或回归批算法。作者发表页可定位代码。 | 把初始化分歧、观测噪声、模型偏差、真实条件变化分开。尤其不能通过 ensemble 的边际覆盖推断其跨行协方差已验证。 [正式发表](https://proceedings.mlr.press/v267/bickford-smith25a.html) · [作者研究页](https://oatml.cs.ox.ac.uk//members/freddie_bickford_smith/) |
| Wang、Sun、Grosse，*Beyond Marginal Uncertainty*，AISTATS 2021，作为补充文献早期来源 | XLL 是使用参考边际归一化后的联合对数似然，meta-correlation 衡量模型与参考预测在相关系数上的一致性。作者用回归和主动学习等实证比较相关质量。这是资格指标，公式见原文。 | 采用留出行上的合法预序列条件 NLL，和对角或固定结构 posterior 同比较。强近似 GP 可作为额外诊断，先报告成本。 [正式发表](https://proceedings.mlr.press/v130/wang21g.html) |
| Ghosh 等，*Active learning of molecular data for task-specific molecular property prediction*，JCP 2025 | HOMO 能量，GP/MBTR、QM9 与两个有机数据集。top 50% GP uncertainty 后聚类并取各簇中心近邻，和 Random、纯不确定性、聚类、目标搜索比较。初始 1,000，固定 B 为 1–8 千或倍增，噪声影响回归优势，目标搜索通常受益。论文报告以测试 MAE 选噪声的对比，不能视为独立确认。 | 给现有 Top25% Hybrid 的阶段性机制提供近邻参照。借鉴在开发集分离回归风险和检索目标。本轮保持 B32 与已冻结噪声分支。 [机构托管发表版及附录](https://acris.aalto.fi/ws/portalfiles/portal/170074321/SCI_Ghosh_etal_J_Chem_Phys_2025.pdf) |
| Yin、Gao、Panapitiya、Saldanha，*Out-of-distribution evaluation of active learning pipelines for molecular property prediction*，RSC Advances 2026 | 在溶剂化能回归中用 evidential deep learning 不确定性从 OOD PubChem 池补充已有 ID 分子，对照随机并评估跨域。该观察主要检验边际不确定性，未提供相同行双端点跨行联合后验。 | 将新分子、熟悉分子新条件分开计数。独立分子划分作为另一次确认，本轮不引进 evidential 损失。 [正式全文](https://pubs.rsc.org/en/content/articlepdf/2026/ra/d5ra08055j) |
| Frederik Eaton、Xin Cui，*Influence functions and regularity tangents for efficient active learning*，arXiv:2411.15292，2024 预印本 | 以逆 Hessian 向量积近似样本权重微扰，计算复杂度的期望变化并构造主动学习启发式。推导和示例回归提供机制证据，缺乏本项目多轮相同任务效能证据。 | 附加 checkpoint 灵敏度分析可以检验参数范数是否与目标风险一致。先完成低成本 EMCM 对照和实际重训，不并行引入 Hessian 校准。 [作者全文 §2.4、§3](https://arxiv.org/html/2411.15292) |
| Nguyen、Paulus、Nair，*Systematic Evaluation of Training Data Generation Strategies for Machine Learning-Based Molecular and Materials Property Prediction*，arXiv:2611.16792，2026 预印本 | 分子和材料性质数据、常规模型与深度模型中比较随机和多种采集策略。作者报告方法效果随表示、目标和模型变化。现阶段仅用作较新的外部对照，未复核其全部预算与代码。 | 启发同状态交叉表：固定采集目标改变表示，以及固定后验改变目标。这个新预印本不增加正式轨迹资格。 [作者预印本](https://arxiv.org/abs/2611.16792) |

论文间共同可迁移的是规范化的风险比较和因子消融。优先依据任务贴合度、独立增量与计算预算。先利用已经有纵向对照的 Hybrid、Random、CW-LCMD 和合法参考域，选择能回答新问题且计算成本可追踪的配置。
