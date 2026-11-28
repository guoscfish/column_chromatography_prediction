# 阶段推进决策

| 阶段 | 决策 | 可核对依据 |
| --- | --- | --- |
| A（3090） | **BLOCKED / 12 of 25** | 双 3090 五 seed 资格通过并完成 12 窗口。两张卡先在新拟合前向失去 CUDA，单次重试在初始化失败。GPFS 已保留两批起点选点和所有封存拟合。需新的兼容 3090。 |
| A（同卡 A100） | **COMPLETE / 40 of 40** | 同设备全部候选和对照已封存，并完成局部响应审计。Gradient-IVR 达到冻结的 Stage A 推进标准。 |
| B | **RUNNING** | 同一张 A100 上由五份冻结 Random L813 分支，Gradient-IVR、Hybrid、CW-LCMD 各到 L909。45 次主拟合和 30 次新增 Hybrid 辅助拟合。[运行合同](receipts/a100_stage_b/queue_contract.json) |
| C | **NO-GO / NOT RUN** | 尚无 Stage B 的中期重训结果和长轨迹资源授权。 |

3090 批次中，QBC32 和 Core-set32 分别只有 1/5 和 2/5 的配对 AULC 优于 Hybrid。同状态诊断中，rank-2 集成的 QBC、IVR、EPIG 近似同序，Gradient-IVR 的条件概率表现较弱。它们可以按计划作为探索性采集目标检验重训效果，概率解释仍受[资格审查](POSTERIOR_QUALIFICATION.md)约束。A/B 推进要求使用同 seed 的归一化 AULC、终点 NRMSE、五 seed 的方向、局部条件响应和成本。阈值及并列顺序在 [FROZEN_CONFIG.json](FROZEN_CONFIG.json)。

Gradient-IVR 是目前唯一进入中期窗口的新方法。长轨迹 Go/No-Go 等待 Stage B 的五 seed 配对和局部响应审计。按 A100 Stage A 的 Gradient-IVR 采集加训练实测 355.3 秒/轮，五 seed 从 L333 到 L1485 合计 180 次主拟合及 180 次梯度提取，预计 17.76 GPU·小时。若核验并延续同卡已有 L429 轨迹，剩余各 165 次，预计 16.28 GPU·小时，无新增 ensemble 拟合。以上为短窗外推；Stage B 完成后用中期实测更新。费用按确认的 A100 小时单价乘相应 GPU·小时，当前无 A100 实际费率回执。Stage C 需另行确认资源和授权。

A100 入围判定绑定本次同卡验证和局部响应工件。[同卡判定](receipts/a100_stage_a/full/a100_screening_decision.json) · [五 seed 汇总](receipts/a100_stage_a/full/method_summary.csv)

Stage B 单独使用 L813–L909 验证曲线。五 seed 同卡 Hybrid 的 L909 平均验证 NRMSE 用作统一标签阈值。相对 Hybrid 的 AULC 和终点均值、至少 4/5 的 AULC 改善、验证局部响应和成本审计在训练前冻结。CW-LCMD 对照结果和计算开销同时纳入长轨迹决策。[冻结规则](A100_STAGE_B_CONFIG.json)
