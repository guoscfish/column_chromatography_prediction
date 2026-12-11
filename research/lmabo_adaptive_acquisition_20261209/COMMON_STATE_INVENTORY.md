# 共同状态清单

[common_state_inventory.csv](common_state_inventory.csv) 含 50 条来源—状态记录。每条保留 seed、当前预算、checkpoint、可验证的有序 L/U 摘要、初始化与训练 RNG、训练合同来源、历史执行卡、包版本摘要、冻结端点尺度、已有反事实和工件资格。相同 L333 起点可能出现在多个研究合同下，跨合同行不可作为独立样本。

| 来源 | 起点数 | 档案资格和比较边界 |
| --- | ---: | --- |
| Task D 共同 L333 | 5 | 同物理 A100 上 A=Current-U IVR、B=Scientific PureLLM、C=Numerical-first。三个臂共享 L333；完整三步是同起点策略比较，L365 或 L397 的臂间不再共享状态。 |
| Task D Scientific L429 | 5 | 5/5 在 GPFS 核验 Task D B 权重、原有序 L/U、M2、实际答卷和训练回执。A1 的两轮 S 前缀全部通过档案校验。 |
| Task D IVR L429 | 5 | 5/5 在 GPFS 核验 Task D A 权重、有序 L/U 和开发支持，与 V3 N 续跑的 L429 起点完全一致。后续 N/N 结果已公开，Scientific 续跑待真实反向转接。 |
| 新版 Scientific L525 | 5 | A1/A2 共用同一 checkpoint，发布的交接文件与逐臂 L525 拟合权重相符。2357 单列原 L493 科学拒绝，并使用独立同卡补跑产生的 L525 交接。 |
| 历史 A7/M2 L525 | 5 | 同一起点同卡比较历史 B32 重放、切换 IVR 和切换 Random。档案的原始 L525 训练和后续分叉执行卡分别定义；表中 GPU 是分叉执行卡。自有 IVR 是另一个 L525 状态。 |
| Numerical V4 L333 | 5 | Phase A/D 起点逐项匹配权重、有序 L/U、上下文、端点尺度和训练设置，物理卡相同。Phase D 五对选样、揭示和首批拟合回执恢复到真实重训。 |
| Numerical V4 L813 | 10 | 五个 IVR-origin 和五个 Core-set-origin 各自同源分叉，窗口 L813–909。跨来源状态不能合并为配对。没有 Scientific 续跑。 |
| Task C 共同 L333 | 5 | 三个实际同卡重训的完整 B32。只对单行替换作比较。祖先权重经过现卡 q50 全点一致及 NRMSE 桥接检查。 |
| 最新 B 主线 L333 | 5 | A/B/C 复用 Task D；D/E/F 来自同卡的 14 个新拟合和一个完全同序的合格复用。E/F 共享候选范围和科学输入，F 另外看到诊断。 |

表中的训练合同文件 SHA 为本地导出文件的原始 SHA。交接记录中的 study/fit 合同 SHA 保留原值。两种摘要各自有明确的计算对象。训练 RNG 是归档的固定 epoch shuffle seed，初始化模型状态 SHA 源自冻结初始化。包摘要为空意味着相应发布的执行收据未包含完整包版本。权重、候选顺序和设备验证需要合取，单独具备某项不授予新分叉资格。

[源交接与初始化台账](../llm_numerical_overnight_20261205/stagewise_anchor_evidence.json) · [Task D 合同](../llm_numerical_overnight_20261205/results/task_d/formal_L429_20261206/frozen_contract_snapshot.json) · [Scientific L525 交接](../llm_numerical_revision_stagewise_20261206/results/a/final_L653/handoffs/) · [2357 独立交接](../llm_numerical_revision_stagewise_20261206/results/a/recovery_2357_L653/handoff_seed2357.json) · [V4 Phase D 回执校核](evidence/v4_phase_d_receipts.csv)

## 可复用边界

L429 的 10 个目标状态均有公开的历史续跑结果。A1 Scientific 历史拟合已在 S-origin 的探索性比较中使用。V3 的 IVR 后续拟合与 V4 Phase A 的实际独立重训结果完全相符，后续复用须保留原设备和桥接记录。十个状态均归探索集。N-origin→S 暂缺真实科学协议资格。 [GPFS 档案核验](GPFS_ADMISSION.md) · [新设备与模型](RUN_20261211.md)

L525 历史与新版的初始 333 行同序，已审四 seed 的新增 192 行交集只有 113、100、103、92，最后一批交集仅 2、1、4、4。两支不同协议、不同标签历史不能以相同预算拼接。 [L525 状态交集审计](../llm_numerical_revision_stagewise_20261206/mechanism/l525_state_overlap.json)

[Phase 0A 复核](PHASE0_EXISTING_EVIDENCE.md) · [状态特征机制分析](MECHANISM_ANALYSIS.md)
