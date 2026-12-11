# Phase 0A · 已有反事实证据

使用已发布的开发集汇总、选样与训练回执、无标签 split 和较新研究的共同状态索引。新增 GPU 拟合、梯度 bank、API 调用及封存测试标签访问均为 0。各 seed 的 combined NRMSE 沿用冻结 L333 尺度。按原始 B32 节点作梯形积分并以该窗宽归一化。相邻窗口有重叠，五 seed 的行划分也有重叠。

## 数值基线与已复核实验

- **V3。** 重算完整 1,110 个模型节点、180 个阶段 AULC、150 个相对 Hybrid 配对差，检查 CSV 提供的 1,005 个选择回执条目中的 B32 数量、唯一性和摘要字段。30 份终点回执存在。L333–1485 六种策略的 AULC 为 IVR **0.399740**、Hybrid K3 **0.408148**、Core-set **0.408880**、CW-LCMD **0.423468**、Fixed Chemical **0.522897**、Random **0.554668**。前缀复用和跨实例后缀受原硬件合同约束。V3 曲线说明 IVR 是最强的已登记全窗均值基线。各方法 L333 后的自有状态已经分化。 [V3 结果](../../studies/active_learning/numerical_al_v3_long_horizon_20261129/reports/sealed_L1485/RESULTS.md) · [本次完整性台账](evidence/v3_integrity.json)
- **V4。** Phase A/B/D 共 200 主拟合、250 模型节点。Fixed-U0 的 Phase A、B 相对 Current-U 的 AULC 均恶化约 0.37%。FL 在 IVR-origin L813–909 节省 83.75% 的流程时间，终点恶化 1.22%，超过 1% 上限。维持既有冻结判定。Phase D 五个已存 A7/M2 实际 B32 与同物理卡 Phase A 数值对照严格配对，四个 seed 首步更优。历史科学生成成本缺少可拆分档案，该 Phase D 只为重放付训练成本。 [V4 结果](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/RESULTS.md) · [Phase D 选择、揭示、拟合散列](evidence/v4_phase_d_receipts.csv)
- **Task D。** 五 seed 三臂、45 次实际拟合。首步 S 的终点均值 0.629281，N 为 0.691792，融合为 0.668484。完整 L333–429 AULC 为 S 0.623281、N 0.646809、融合 0.640594；终点为 0.548509、0.555411、0.563257。两个指标的均值均由 S 领先。全窗 AULC 的逐 seed 胜者仍有 N 三个、S 两个。 [原逐轮与融合结果](../llm_numerical_overnight_20261205/OVERNIGHT_REPORT.md) · [逐 seed 学习曲线](evidence/learning_curve_nodes.csv)
- **Task C。** 从同一 L333 实际冷启动拟合三种 B32，15 次训练约 489 秒、0 新 bank、0 API。原 IVR、科学单替换、匹配数值单替换的 L365 NRMSE 均值为 0.691792、0.680648、0.683913。科学单替换 5/5 优于原 IVR，4/5 优于匹配替换。单行机制证据的范围限于已配对的局部干预。 [原任务](../llm_numerical_overnight_20261205/TASK_C.md) · [重算输入](evidence/task_C_measured.csv)
- **历史 Task B。** 同卡继续使用已存历史批次、切换 IVR、切换 Random 和自有 IVR 共 180 拟合、90 bank、0 API。自有 IVR 仅作独立起点参照。切换到 L813 的局部 AULC 平均降低 0.014324，终点降低 0.018793，原 3% 护栏因 seed 2357 终点恶化约 4.57% 未通过。 [原运行合同](../llm_numerical_overnight_20261205/TASK_B_RUN.md) · [终态判定](../llm_numerical_overnight_20261205/results/task_b/L813/decision.json)
- **Scientific PureLLM 续跑。** 同卡五个 L525 状态的 A1/A2 配对均封存，L525–653 的 AULC 由 0.424298 降至 0.415449，终点由 0.384330 降至 0.376410，均为 3/5 改善。2357 原科学失败与补跑并存，补跑起点不覆盖原失败档案。 [五 seed 合并结果](../llm_numerical_revision_stagewise_20261206/SUPPLEMENTAL_2357.md)
- **最新 B 主线。** 五个 L333 的 A–F 实际比较重现 F−B −0.004623（3/5），F−E +0.001212（2/5），F−D +0.000125（3/5）。A/B/C 复用匹配 Task D，D/E/F 产生 14 新拟合，E-887 同序无变化复用原拟合。F 代理 gain 在 5/5 高于 E，实际 NRMSE 仅 2/5 改善。 [原逐 seed 明细](../llm_numerical_revision_stagewise_20261206/RESULTS.md) · [真实拟合表](evidence/revision_B_measured.csv)

## 局部互补性

对每个起点、每个固定窗口计算 `Δ = AULC(N) − AULC(S)`，负值支持 N。若科学臂为存档重放，结果保持重放标签。Oracle 对每个已观测配对的 AULC 取较小值，并计算相对固定 S 和 N 的差。不同窗口的 oracle 无法合并为闭环可执行轨迹。

| 共同起点及窗口 | Δ AULC | N AULC 胜 seed | Δ 终点 NRMSE | Oracle 节省 vs S / N |
| --- | ---: | ---: | ---: | ---: |
| Task D · L333–365 | +0.031256 | 2/5 | +0.062511 | 0.002094 / 0.033349 |
| Task D · L333–397 | +0.032411 | 2/5 | +0.004622 | 0.003047 / 0.035458 |
| Task D · L333–429 | +0.023528 | 3/5 | +0.006902 | 0.006424 / 0.029952 |
| Scientific · L525–557 | −0.004103 | 4/5 | −0.008207 | 0.008283 / 0.004179 |
| Scientific · L525–589 | −0.007500 | 3/5 | −0.013588 | 0.012388 / 0.004888 |
| Scientific · L525–653 | −0.008850 | 3/5 | −0.007920 | 0.014848 / 0.005998 |
| V4 历史首批重放 · L333–365 | +0.020699 | 1/5 | +0.041398 | 0.000221 / 0.020920 |
| 历史继续重放 · L525–813 | −0.014324 | 4/5 | −0.018793 | 0.014978 / 0.000654 |

Task D 的 6101 对三步 AULC 均值有很强影响。该 seed 的 Δ 为 +0.116076，五条合计约 +0.117640，对其余四条做敏感性核查，均差约 +0.000391。Scientific L525 的 2357 在 L557 的终点改善而到 L653 恶化；887 的 L653 终点改善而同窗 AULC 恶化。汇报完整五条，稳健性核查保留作敏感性分析。 [逐 seed 真实收益和局部 oracle](evidence/paired_local_outcomes.csv) · [11 窗汇总](evidence/local_oracle_summary.csv) · [历史热图](evidence/historical_paired_aulc.png)

## 端点、局部响应和成本

Task D L429 的 S→N 两端点 RMSE 均值为 V1 3.9455→4.0243 mL、V2 7.8550→7.8448 mL。Scientific L653 为 V1 2.8602→2.7648 mL、V2 5.2718→5.2375 mL。严格 PE/EA 响应 MAE 的 N−S 在 Task D L429 为 −0.2145/−0.3272 mL，Scientific L653 为 −0.1195/+0.0394 mL。样品 `V/ul` 在严格匹配时保持密度一致，因此量变轴与模型中 `Density g/ml × V/ul` 的上样质量相关。Scientific L653 的该轴差值为 +0.00988/+0.00580 mL。另一个物理量 `Volume of loading solvent/ul` 是上样溶剂体积，Scientific L653 两端点为 −0.01993/+0.02225 mL，仅 1/5 seed 有严格支持。所有窗口都保留逐 seed 的支持分母和缺行。 [逐 seed 端点](evidence/learning_curve_nodes.csv) · [三个轴的配对 MAE](evidence/paired_condition_response.csv)

Task D 的 A/B/C 主训练 580.22/610.05/562.61 秒，25 个新 bank 共耗时 7,766.91 秒（五个共享初始 bank 只计一次）。科学动作受资格、修复和恢复影响，Task D 账本为 44 笔物理请求，估算完成项 39.8472064 网关单位，含失败预留与对账项共 47.4717252 单位。新版续跑 A1/A2 主拟合墙钟 1824.35/1097.08 秒，新增 20 个 A2 bank 共 6232.25 秒。新版 A/B 与补跑合账 65 笔物理请求、68.750326 保守网关单位，原 Task D 独立。历史成本与本轮授权分开。 [Task D GPU 台账](../llm_numerical_overnight_20261205/results/task_d/formal_L429_20261206/cost_by_arm_and_shared_requests.csv) · [Task D API 台账](../llm_numerical_overnight_20261205/results/task_d/formal_L429_20261206/api_through_L429.json) · [续跑 GPU 台账](../llm_numerical_revision_stagewise_20261206/results/a/five_seed_with_supplemental_2357/a_gpu_cost.csv) · [续跑 API 台账](../llm_numerical_revision_stagewise_20261206/results/api/with_supplemental_2357/api_summary.json)

## 复现和缺口

在仓库根执行。较新机制表来自包含 `2bc65709e` 的研究工作区；同一 checkout 已含该归档时可省略 `--newer-repo-root`。表格复算只读取明确指定的汇总、回执和无标签 split。第二条命令需现有 Matplotlib 环境。

```bash
python -m research.lmabo_adaptive_acquisition_20261209.audit_existing \
  --newer-repo-root "$LATEST_RESEARCH_CHECKOUT"
python -m research.lmabo_adaptive_acquisition_20261209.plot_existing
```

[历史学习曲线](evidence/historical_learning_curves.png) · [共同状态工件缺口](COMMON_STATE_INVENTORY.md) · [代理信号与状态摘要](MECHANISM_ANALYSIS.md)
