# 柱层析预测与主动学习

用分子几何和实验条件预测柱层析保留体积。当前预测器为 **QGeoGNN-V2**，研究集中在 **4g 主动学习与 LLM 选样**。

## 从这里开始

| 想了解什么 | 阅读入口 |
| --- | --- |
| 4g Scientific 与 IVR 的切换时机、重复训练和分子覆盖 | [12 月 13 日研究报告](research/scientific_ivr_generalization_20261213/REPORT.md) · [三轮研究与复核入口](research/README.md) |
| 已完成的研究及其适用范围 | [当前研究状态](docs/NEXT_STAGE_DECISION.md) |
| 五种子 CW-visible Free LLM | [L1485 最终报告](reports/free_cw_final_20261112/README.md) |
| 五种子 NoCW 与 CW-gradient LCMD | [L1485 验收记录](studies/active_learning/nocw_vs_cw_lcmd_five_to1485_20261112/reports/final_export_acceptance_20261116.json) |
| EPIG v2 与 IVR 配对比较 | [L1005 验证结果](studies/active_learning/epig_prediction_oriented_v2_20261117/RESULTS.md) |
| 各项研究的协议与结果 | [研究索引](studies/README.md) |
| 目录用途与保留规则 | [仓库与文档指南](docs/README.md) |
| 模型和选样代码 | [代码地图](src/qgeognn_al/README.md) |
| 脚本怎样运行 | [脚本索引](scripts/README.md) |

主动学习与 LLM 主实验直接在 `main` 维护和提交，不另开工作分支；只有用户明确要求时才例外。迁移学习的冻结归档分支继续保留。

## 迁移学习已归档

冻结分支：`codex/archive-transfer-20261028`，归档日期：2026-10-28。迁移学习的完整代码、专用入口、实验、报告与测试保存在该分支，**停止维护，不再跟随 main 更新**。

main 完整保留 Free LLM 的实现、协议、记录和续跑入口，并保留其冻结校验必需的 28 个源文件，以及主动学习依赖的历史公共函数和数据锚点。归档范围、校验值与兼容依赖见[分离清单](docs/repository/RESEARCH_SCOPE.json)，阅读和复现方式见[仓库指南](docs/README.md#迁移学习归档)。

## 验证

从仓库根目录使用已有 Conda `fish` 环境：

```bash
KMP_DUPLICATE_LIB_OK=TRUE conda run --no-capture-output -n fish pytest -q
python3 scripts/audit_repository_hygiene.py
```

原始数据、冻结划分和有效检查点按保留规则维护；本地运行缓存不随 Git 分支发布。新克隆所需的预测器检查点说明见[4g 资格验证](studies/predictor/final_4g_qualification/README.md)。
