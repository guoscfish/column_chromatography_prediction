# 阶段推进决策

| 阶段 | 决策 | 可核对依据 |
| --- | --- | --- |
| A（3090） | **BLOCKED / 12 of 25** | 双 3090 五 seed 资格通过并完成 12 窗口。两张卡先在新拟合前向失去 CUDA，单次重试在初始化失败。GPFS 已保留两批起点选点和所有封存拟合。需新的兼容 3090。 |
| A（同卡 A100） | **COMPLETE / 40 of 40** | 同设备全部候选和对照已封存，并完成局部响应审计。Gradient-IVR 达到冻结的 Stage A 推进标准。 |
| B | **COMPLETE / 15 of 15** | 同卡五 seed 均跑到 L909，完成局部响应审计。[配对结果](receipts/a100_stage_b/full/same_card_pairs.csv) |
| C | **NO-GO / NOT RUN** | Stage C 为 **NO-GO**。平均 AULC 高于 Hybrid，AULC 仅 2/5 个 seed 改善，低于 4/5 门槛。 [推进判定](receipts/a100_stage_b/full/stage_c_proposal.json) |

3090 批次中，QBC32 和 Core-set32 分别只有 1/5 和 2/5 的配对 AULC 优于 Hybrid。同状态诊断中，rank-2 集成的 QBC、IVR、EPIG 近似同序，Gradient-IVR 的条件概率表现较弱。它们可以按计划作为探索性采集目标检验重训效果，概率解释仍受[资格审查](POSTERIOR_QUALIFICATION.md)约束。A/B 推进要求使用同 seed 的归一化 AULC、终点 NRMSE、五 seed 的方向、局部条件响应和成本。阈值及并列顺序在 [FROZEN_CONFIG.json](FROZEN_CONFIG.json)。

Stage C 为 **NO-GO**。平均 AULC 高于 Hybrid，AULC 仅 2/5 个 seed 改善，低于 4/5 门槛。 按 Stage B 实测速率外推，Gradient-IVR 若从 L333 重跑需要 180 次主拟合和 180 次梯度提取，约 22.25 GPU·小时。若核验并延续同卡 L429 轨迹，余下各 165 次，约 20.40 GPU·小时，零辅助拟合。费用按确认的 A100 小时单价乘所需 GPU·小时，当前无实际费率回执。本轮没有长轨迹入围，实际新增长轨迹拟合为零。

A100 入围判定绑定本次同卡验证和局部响应工件。[同卡判定](receipts/a100_stage_a/full/a100_screening_decision.json) · [五 seed 汇总](receipts/a100_stage_a/full/method_summary.csv)

Stage B 单独使用 L813–L909 验证曲线。五 seed 同卡 Hybrid 的 L909 平均验证 NRMSE 用作统一标签阈值。相对 Hybrid 的 AULC 和终点均值、至少 4/5 的 AULC 改善、验证局部响应和成本审计在训练前冻结。CW-LCMD 对照结果和计算开销同时纳入长轨迹决策。[冻结规则](A100_STAGE_B_CONFIG.json)

本次 Stage B 全部窗口训练用时 4 小时 49 分 40 秒，随后完成 4 分 22 秒的审计。收尾阶段观测到其他 CUDA 进程同卡运行，时间是实际资源条件下的墙钟实测。
