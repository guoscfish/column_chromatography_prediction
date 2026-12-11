# LMABO 迁移复现 · QGeoGNN 柱色谱预测主动学习

2026-12-09 至 2026-12-11。已完成历史审计、S/N 控制器实现及 Phase 0B 的 **10/10 个 L429–493 双轮配对**。十个起点各有一臂历史结果已公开，前瞻 Phase 1 合格起点为 0/10。Phase 1 和闭环 Phase 2 均为 **NOT_RUN**。 [实测结果](PHASE0_COUNTERFACTUAL_RESULTS.md) · [续跑与模型资格](RUN_20261211.md)

## 研究证据

Task D 的 L333–429 归档中，Scientific 的 AULC 为 0.623281，Current-U IVR 为 0.646809，差值主要受 seed 6101 影响。五个新版 Scientific L525 同源对照中，切换 IVR 后 L525–653 的 AULC 从 0.424298 降至 0.415449，三个 seed 改善。两个窗口均出现胜负反转。当前待验证的问题是能否从允许的、实验前可用的状态信息预测这些反转。 [历史证据和局部 oracle](PHASE0_EXISTING_EVIDENCE.md) · [机制分析](MECHANISM_ANALYSIS.md) · [阶段裁决](NEXT_STAGE_DECISION.md)

L429–493 中，Scientific 起点切换 IVR 将平均 AULC 从 0.528682 降至 0.507425，4/5 个 seed 改善。IVR 起点保持 IVR 的 AULC 为 0.525075，切换 Sol/max Scientific 为 0.533104，后者在 2/5 个 seed 改善。两组 Scientific 的模型、推理等级及记忆入口随起源一同变化，结果按组解释。 [双起源短窗](PHASE0_COUNTERFACTUAL_RESULTS.md) · [IVR 起点逐 seed 结果](evidence/N_ORIGIN_RESULTS.md)

## 研究索引

| 内容 | 入口 |
|---|---|
| 论文、公开代码、必要改造及实现差异 | [SOURCE_METHOD_MAP.md](SOURCE_METHOD_MAP.md) |
| GitHub 基准、最新研究分支、设备及依赖 | [LATEST_REPOSITORY_AUDIT.md](LATEST_REPOSITORY_AUDIT.md) · [SOURCE_SHA256SUMS](SOURCE_SHA256SUMS) |
| 冻结设计、数据边界、评估方式及推进门槛 | [PROTOCOL.md](PROTOCOL.md) |
| Light State 白名单、控制器、事实校验 | [STATE_SCHEMA.md](STATE_SCHEMA.md) · [controller.py](controller.py) |
| S→N、N→S、N-origin M2 转接与 live 资格 | [SCIENTIFIC_STATE_TRANSITIONS.md](SCIENTIFIC_STATE_TRANSITIONS.md) · [scientific_switch.py](scientific_switch.py) |
| 12 月 11 日的实际 GPU、API 路由与工作记录 | [RUN_20261211.md](RUN_20261211.md) · [Light 路由](LIGHT_SOL_ROUTE.md) · [Scientific 路由](SCIENTIFIC_SOL_ROUTE.md) |
| 共同状态清单、缺失与工件绑定 | [GPFS_ADMISSION.md](GPFS_ADMISSION.md) · [COMMON_STATE_INVENTORY.md](COMMON_STATE_INVENTORY.md) · [common_state_inventory.csv](common_state_inventory.csv) |
| Phase 0A 配对、状态特征、每 seed 误差和成本 | [PHASE0_EXISTING_EVIDENCE.md](PHASE0_EXISTING_EVIDENCE.md) · [逐状态收益](evidence/paired_local_outcomes.csv) · [特征关联](evidence/feature_associations.csv) · [留一 seed](evidence/feature_loso.csv) · [逐轮误差](evidence/learning_curve_nodes.csv) |
| 历史图形 | [学习曲线](evidence/historical_learning_curves.png) · [逐 seed 局部 AULC 热图](evidence/historical_paired_aulc.png) |
| Phase 0B 两类起点、实测短窗和完成分母 | [PHASE0_COUNTERFACTUAL_RESULTS.md](PHASE0_COUNTERFACTUAL_RESULTS.md) · [phase0b_preflight.json](phase0b_preflight.json) |
| 控制器基线和前瞻评估入口 | [POLICY_COMPARISON.md](POLICY_COMPARISON.md) · [evaluate.py](evaluate.py) |
| GPU、bank、物理 API 尝试和条件预算 | [COMPUTE_AND_API_COST.md](COMPUTE_AND_API_COST.md) |

## 本地复现

从仓库根运行。使用项目 Conda 环境的 Python 3.11、pytest、Torch 和 Matplotlib。设置 `LATEST_RESEARCH_CHECKOUT` 为含最新研究归档 `df737eb29` 的现有工作区路径。历史审计和绘图只消费列明的开发汇总、公开选择/训练审计及无标签划分。

```bash
conda activate fish
export KMP_DUPLICATE_LIB_OK=TRUE
python -m research.lmabo_adaptive_acquisition_20261209.preflight
python -m research.lmabo_adaptive_acquisition_20261209.audit_existing \
  --newer-repo-root "$LATEST_RESEARCH_CHECKOUT"
python -m research.lmabo_adaptive_acquisition_20261209.plot_existing
python -m pytest -q research/lmabo_adaptive_acquisition_20261209 \
  research/llm_numerical_overnight_20261205/test_llm_protocol.py \
  studies/active_learning/pure_llm_v3_20261124 \
  studies/active_learning/numerical_al_v4_method_improvement_20261202/tests
```

数值来源的五个 Scientific 分叉均在经桥接的 42055 完成两轮。原有选择器、Scientific Prompt、训练架构和 IVR 数学实现沿用已有冻结代码。 [复算指令](RUN_20261211.md#复算入口)

组合回归共 156 项通过，覆盖路由、逐次扣款核对、Scientific 恢复和历史训练协议。
