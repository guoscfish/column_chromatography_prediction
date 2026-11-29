# 给 Work 的论文原图裁剪清单

图号、版本和指标均按下表来源使用。页码是 PDF 从 1 起计数的物理页。裁切时保留图内坐标、单位、轴断点、面板字母与必要图例。中文讲解另外用可编辑形状标注。优先使用出版方 PDF 或其独立矢量图，保留作者、年份、Venue 与图号。

| PPT 页 | 文献与可用裁剪 | 核验与讲述口径 | 原始来源 |
|---|---|---|---|
| P01、P02 | Wu 等，*Chem* 2025，Fig. 1 装置；Fig. 2D–E 分子几何与模型。 | 出版版图注明确对应这两处。P01 取 Fig. 1 的装置区域，P02 分开裁 Fig. 1 及 2D–E。两张图中的过程与本地 AL 回放为不同证据。需要原出版 PDF 或出版方独立图文件。 | [ScienceDirect 正式版](https://www.sciencedirect.com/science/article/pii/S2451929425001883) |
| P08 | Akke 等，*LLM sequential decision making under uncertainty in biochemical domains*。 | arXiv:2609.33061，2026 预印本。仅作行为审计研究的文献背景，本页无须原图。 | [arXiv](https://arxiv.org/abs/2609.33061) |
| P09 | Parkar 等，SelectLLM 2024 v7，**Fig. 3，PDF 第 3 页**。 | 保留 coreset grouping 和组内提示选样。Fig. 2 检查 LLM 分析能力，方法流程对应 Fig. 3。 | [官方预印本 PDF](https://arxiv.org/pdf/2401.16553v7) |
| P09 | Azeemi 等，ActivePrune，*Findings of EACL* 2026，**Fig. 1，PDF 第 2 页**。 | 裁完整两阶段及重加权箭头。最高 74% 指与其他基于 LLM 打分的剪枝法相比的端到端 AL 时间降幅。 | [ACL Anthology PDF](https://aclanthology.org/2026.findings-eacl.229.pdf) |
| P09 | Bayer 等，ActiveLLM，*TACL* 2026。 | 文本 few-shot 场景小注即可。 | [ACL Anthology](https://aclanthology.org/2026.tacl-1.1/) |
| P11 | Bickford Smith 等，EPIG，AISTATS 2023，**Fig. 1，PDF 第 2 页**。 | 同一训练例上的候选、目标分布和颜色含义要保留。可只截数据分布、BALD 与两种 EPIG 最相关栏，清楚标原论文方法示例。 | [PMLR PDF](https://proceedings.mlr.press/v206/bickfordsmith23a/bickfordsmith23a.pdf) |
| P14 | Nguyen、Paulus、Nair，Systematic Evaluation，2026，**Fig. 4 与 Fig. 6**。 | Fig. 4 用于 RS/US/DS 在同一表示和任务下的比较，Fig. 6 用绝对误差解释 SchNet 与传统模型。N10% 为达到本模型全数据参考误差 +10% 范围所需的样本数，跨模型比较需看绝对误差，SchNet 的阈值在预算内未必可达。 | [arXiv PDF](https://arxiv.org/pdf/2611.16792) |
| P14 | ActiveFusion，*JCIM* 2026；Minimizing data requirements，*Nature Computational Science* 2026。 | 用文字小卡片。后者的 60 项任务、100 种采样算法结论针对预先定义的候选库。ActiveFusion 用于表示和采集交互的动机。 | [ActiveFusion 正式 PDF](https://pubs.acs.org/jcisd8/article-pdf/66/18/11683/68455118/acs.jcim.6c01708.pdf) · [Nature 正式版](https://www.nature.com/articles/s43588-026-01076-9) |
| P21 | Mottafegh、Ahn，HILO，*JCIM* 2026。主稿指定正式版 **Fig. 5g–i**，可选 Fig. 2。 | ACS 摘要核实时确认 Ugi 与 P3HT–CNT 和 AWCD 的撤回机制。正式版正文章节及 5g–i 面板尚缺可核 PDF，插图前请用期刊授权副本确认坏先验条件、阈值、面板字母和图注。旧 OpenReview 稿与正式版图号不可混用。 | [ACS 正式记录](https://pubs.acs.org/jcisd8/article/66/15/8833/5207735/Adaptive-human-in-the-loop-optimization-using) |
| P21 | Chang 等，LLINBO ArXiv 初版（2025），**v1 Fig. 1，PDF 第 1 页**。 | 需要完整三机制时锁定 2025 v1。2026 v3 的 Fig. 1 已改为 Constrained 单步示例。讲不同版本结果时逐图标版次，3D 打印与理论范围按使用版本确认。 | [v1 PDF](https://arxiv.org/pdf/2505.14756v1) · [v3 PDF](https://arxiv.org/pdf/2505.14756v3) |
| P22 | Yuan 等，LGBO，ICLR 2026，**Fig. 1，PDF 第 6 页；Fig. 4，PDF 第 10 页**。 | Fig. 1 取预测均值区域偏移及采集闭环。Fig. 4 优先裁左侧 Fe–Cr 湿实验优化曲线，保留 hollow marker 表示的截至当前最优及图例。论文报告约 6 轮达到最佳已观测值的 90%，比较方法需超过 10 轮。 | [ICLR 正式 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/85381f4549b5ddf1d48e2e287d7d3d15-Paper-Conference.pdf) |
| P23 | Ngo 等，LMABO，ICLR 2026，**Fig. 2，PDF 第 9 页；Table 2，PDF 第 7 页**。 | Fig. 2 策略选择行为跨题、跨运行汇总。Table 2 的 Mean RP 为各题先将 10 seed 的 simple-regret AUC 平均，再除以该题最小方法 AUC，最后跨题平均；越低越好。完整 LMABO 1.21，去除剩余预算 1.40，去除 GP model characteristics 1.50，去除避免低效采集函数的指令 1.92。 | [ICLR 正式 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1b7a29fe9759d4c9d23f78738e40b42-Paper-Conference.pdf) |
| P24 | Ranković 等，GOLLuM，*Nature Machine Intelligence* 2026，**Fig. 1c 与 Fig. 2**。 | 出版站图注中，1c 为优化闭环，2 为跨领域优化结果。保留 23 个任务、从 10 个低表现起点开始、50 次实验预算及 top-5% coverage。36.3% 对领域特征 GP 的 29.7%，另报告达到传统 GP 最终表现所需迭代数的中位减少约 41%。用出版方原图或 PDF，勿混用预印本版图号。 | [Nature 正式版](https://doi.org/10.1038/s42256-026-01283-z) |
| P25 | Yuh 等，BMD，arXiv 2026，**Fig. 1，PDF 第 2 页；Table 2，PDF 第 7 页；Fig. 5/6，PDF 第 8 页**。 | Table 2 从 A 直接 ICL 到 B 显式模型预测、C 加 SMC 拟合、D 按 Model Evidence 选择。各基准预测误差对 A 归一化，Overall 为四个基准的几何均值，A/B/C/D 依次 1.000/0.613/0.369/0.214。Fig. 5 用于 Joint EIG，Fig. 6 用于反馈组件。 | [arXiv PDF](https://arxiv.org/pdf/2610.25747) |

各图均从原出版来源裁切。论文原图裁切与 PPT 排版由 Work 执行。

## 图号版本提示

LLINBO 的 v1/v3 Fig. 1 属于不同图，P21 如同时引两篇论文，先突出 HILO 的错先验场景，再用 LLINBO v1 三机制小图。SelectLLM 用 v7 Fig. 3。LGBO 正式 PDF 在本轮核验的 SHA-256 为 `9bce8ffa9362367ff366522d10e36977722848c2f8e2059def63b0cf0b27ef5f`。
