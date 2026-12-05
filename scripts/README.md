# 脚本索引

从仓库根目录使用 Conda `fish` 环境。入口存在并不意味着需要重新启动实验；复现先核对冻结协议和输出目录。

## 已完成研究的报告入口

| 研究 | 报告与复现入口 |
| --- | --- |
| NoCW 与 CW-gradient LCMD | 五种子均已完成至 L1485。可直接核对[配对结果](../studies/active_learning/nocw_vs_cw_lcmd_five_to1485_20261112/reports/paired_summary.json)和[逐预算曲线](../studies/active_learning/nocw_vs_cw_lcmd_five_to1485_20261112/reports/validation_curves.csv)。 |
| CW-visible Free32 | 五种子均已完成至 L1485。原始运行回执的再导出命令见[最终报告](../reports/free_cw_final_20261112/README.md)。 |
| 历史混合模型 Free32 与原梯度 LCMD32 | `report_free_lcmd.py` 可从已提交的数值快照离线重绘，命令见[历史对照报告](../reports/free_lcmd_five_seeds_to1485_20261026/REPORT.md#重绘与复现)。 |
| EPIG v2 与 IVR | 五种子均已完成至 L1005。[研究说明](../studies/active_learning/epig_prediction_oriented_v2_20261117/README.md)提供封存检查、科学证据核验和报告刷新命令。 |

## 研究入口

以下文件均位于 `scripts/studies/`，细节以[研究索引](../studies/active_learning/README.md)和对应协议为准。

| 研究 | 入口 |
| --- | --- |
| 预测器工程与资格验证 | `run_final_v2_engineering.py`、`run_final_4g_qualification.py`、`summarize_final_4g_qualification.py` |
| 连续主动学习与对照 | `run_qgeognn_v2_row_sequential_b32.py`、`run_qgeognn_v2_4g_row_small_batch_benchmark.py`、`run_qgeognn_v2_row_hybrid_extension.py`、`run_qgeognn_v2_4g_row_lcmd_pilot.py` |
| 固定预算与效率复核 | `run_qgeognn_v2_batch_adaptivity.py`、`summarize_qgeognn_v2_adaptivity.py`、`report_qgeognn_v2_efficiency.py` |
| 机制筛选与 IVR | `run_qgeognn_v2_4g_row_innovation_screen.py`、`run_qgeognn_v2_row_kernel_ivr_b32.py`、`run_ivr_mechanism_audit.py`、`report_ivr_mechanism_diagnostics.py` |
| CW 因子对照与诊断 | `run_cw_geometry_feedback.py`、`report_cw_geometry_feedback.py`、`report_cw_selection_diagnostics.py`、`audit_cw_factorial_delivery.py` |
| CW 延长与核验 | `run_cw_factorial_extension.py`、`run_cw_factorial_to1005.py`、`continue_cw_factorial_to1005.py`、`audit_cw_factorial_extension.py`、`audit_cw_factorial_to1005.py` |
| LLM Scientist | `run_qgeognn_v2_row_llm_scientist.py` 及 V3 / V3.2 的独立冻结入口 |
| 双专家选样 | `run_qgeognn_v2_row_llm_dual_expert.py`、`report_dual_expert_continuation.py` |

`prepare_cw_confirmation.py` 只做候选资格和未用种子预检，不训练或调用 LLM。`build_qgeognn_v2_row_master_report.py` 等历史报告入口保留原研究范围，不能代替当前报告。

## 历史兼容依赖

预测器历史资格验证和等价性对照仍保留。顶层 `run_e0_4g_baseline.py`、`run_e1_signal_qualification.py`、`run_e2_4g_active_learning.py` 等是早期数据/模型依赖；`al_engine.py`、`al_acquisition.py`、`qgeognn_graphs.py` 为兼容入口。

`run_e0_8g_controls.py` 与 `run_e0_8g_transfer.py` 因仍被公共图缓存加载路径引用而保留原字节。迁移专用入口已移入 `codex/archive-transfer-20261028`。新逻辑写入[科学包](../src/qgeognn_al/README.md)，不继续把历史运行器当公共库扩展。

## 维护与恢复

- `audit_repository_hygiene.py`：只读核验分支、归档、恢复、保护锚点与导入边界。
- `audit_datasets.py`：数据检查，会读取标签值，不是盲预检。
- [退役登记](../docs/repository/RETIREMENTS.json)：一次性完成脚本的原路径、哈希、恢复提交与证据入口。
- [分离清单](../docs/repository/RESEARCH_SCOPE.json)：此次迁移归档和文档合并去向。

### 清理本地中间产物

从仓库根目录运行下列命令预览范围。加 `--apply` 执行。两个脚本默认只处理超过七天的文件。

```sh
python3 scripts/clean_local_caches.py
python3 scripts/clean_archived_free_cw.py
```

- 缓存清理只处理被 Git 忽略的 Python 缓存和 Finder 元数据。
- Free-CW 清理核对已完成实验的 Git 归档散列，只处理路径和原始字节均匹配的本地传输回执。旧版成本报表依赖本地回执，重算前可运行 `python3 scripts/clean_archived_free_cw.py --restore` 恢复缺失文件。恢复依据归档记录的 `path` 和 `raw_utf8`，遇到已有同路径文件会跳过。 [Free-CW 归档](../reports/free_cw_final_20261112/README.md)

完成的专题可以快进合入 `main` 后移除临时分支。旧 PureLLM A7/M2 完整实验使用归档标签 `archive/purellm-a7-final-20261130`，指向审计引用的原提交。

```sh
git fetch origin tag archive/purellm-a7-final-20261130
git show archive/purellm-a7-final-20261130:reports/purellm_a7_final_20261130/README.md
```

复现旧研究使用原提交的独立工作副本和独立输出；不要把旧脚本直接复制进活跃流程。目录约定与产物保留规则统一见[仓库指南](../docs/README.md)。
