# 柱色谱导师汇报图件

以 01 的页码索引。图源取自 GitHub 主分支和经本地封存核验的历史材料，主分支比对见 [GitHub 与本地来源核对](source_audit/GITHUB_AND_LOCAL.md)。

- [素材清单](ASSET_MANIFEST.md) 给出每页图件与数据、协议、范围、SHA-256。表格版为 [ASSET_MANIFEST.csv](ASSET_MANIFEST.csv)。
- [数值审计](NUMERIC_AUDIT.md)、[逐图 QA](QA_REPORT.md) 和 [主稿勘误](FACT_CORRECTIONS.md) 对应工作范围。
- [论文原图裁剪清单](paper_requests/WORK_PAPER_CROPS.md) 和 [待处理项](MISSING_AND_PENDING.md) 供 Work 制作时使用。

新图在 `plots/`，六张复用图的原版在[上一版汇报图件](../advisor_ppt_20261118/README.md)。PNG 为 16:9、3840×2160 或 4000×2250，便于投影。新图的 SVG 保留文本节点，PDF 为单页矢量。复用图可用附带脚本重导 SVG。编辑或跨平台打开 SVG 后请检查中文换行。适合投影的字体可选思源黑体／Noto Sans CJK SC，或脚本记录的 Arial Unicode MS／Heiti SC。为防字体替换造成位移，直接展示时可使用 PNG。


P06 使用 [五策略同轴新版主图](plots/P06_combined_learning_curves.png)。Random32 的五 seed 均值画至 L1005，四个原策略画至 L1485。F02 保留为长期 AULC 与终点的补充图。

## 离线复绘

请在解压目录内运行。需 Python 3、Matplotlib、NumPy、pandas 和可用中文字体。建议在复绘目录运行，原始交付图可以保留在另一份解压副本内。

```sh
python scripts/plot_mechanisms.py --use-bundled-data
python scripts/plot_numeric_learning.py
python scripts/plot_research_mechanisms.py
python scripts/replot_reused_assets.py --editable-svg --output plots/reexports
```

`source_audit/` 含逐点读数、可编辑备查表和回执哈希。`scripts/audit_numeric_learning.py`、`scripts/audit_replay_assets.py` 为完整本地资料复算时的入口。`legacy/scripts/` 含既有图的原绘图模块。所有脚本只用于资料核验和绘图。

Codex 交付范围为图件、读数、复算和来源记录。Work 负责排版及原论文图使用。
