# Work 交接中的待处理项

## 原论文图

使用 [论文原图裁剪清单](paper_requests/WORK_PAPER_CROPS.md) 完成裁切和作者/年份/venue/图号标注。清单给出已核位置、可裁范围、坐标和分母。下列来源需要 Work 取原件时关注。

- **P01/P02 Wu 2025**。确认正式版 Fig. 1 为装置、Fig. 2D–E 为分子几何和网络。当前提供给 Codex 的三份附件中没有该原 PDF。可用已经附在 Work 的原 PDF 或出版方独立图。 [出版方原文](https://www.sciencedirect.com/science/article/pii/S2451929425001883)
- **P21 HILO**。已核对出版方摘要与 AWCD 的使用口径。ACS 正式版 5g–i 图框和坐标仍需从授权 PDF 复核。 [ACS 出版记录](https://pubs.acs.org/jcisd8/article/66/15/8833/5207735/Adaptive-human-in-the-loop-optimization-using)
- **P24 GOLLuM**。已定位出版版 Fig. 1c 和 Fig. 2 图注和指标。Work 从正式 PDF 或 Nature 独立图提取后裁切。 [Nature 正式版](https://doi.org/10.1038/s42256-026-01283-z)

## 数据边界

- MaxDet 的五 seed 共同窗止于 L909，五 seed 完整 L1005 的格位保留为空。BALD 没有完整 Row 训练轨迹。
- GP 原概率资格保留为未完全通过。P12 右图按已完成的开发性配对比较解读。P15 只有两 seed，P16 仅涉及同状态选样结构。
- 历史 Kernel-IVR、MaxDet 部分验证审计和 P19 隔离检查来源是本机封存文件。GitHub 独立副本可用本包的经过验证的派生读数重绘，复算原始审计时需要对应本机归档。逐文件 SHA-256 见 [来源清单](source_manifest.json) 及 [曲线原始证据哈希](source_audit/numeric_learning_provenance.json)。
- [主稿词句与精度勘误](FACT_CORRECTIONS.md) 等待用户决定是否同步到 01/03。
