# 阶段推进决策

| 阶段 | 决策 | 可核对依据 |
| --- | --- | --- |
| A（3090） | **BLOCKED / 12 of 25** | 双 3090 五 seed 资格通过并完成 12 窗口。两张卡先在新拟合前向失去 CUDA，单次重试在初始化失败。GPFS 已保留两批起点选点和所有封存拟合。需新的兼容 3090。 |
| A（同卡 A100） | **COMPLETE / 40 of 40** | 同设备全部候选和对照已封存，并完成局部响应审计。Gradient-IVR 达到冻结的 Stage A 推进标准。 |
| B | **RUNNING** | 同一张 A100 上由五份冻结 Random L813 分支，Gradient-IVR、Hybrid、CW-LCMD 各到 L909。45 次主拟合和 30 次新增 Hybrid 辅助拟合。[运行合同](receipts/a100_stage_b/queue_contract.json) |
| C | **NO-GO / NOT RUN** | 尚无 Stage B 的中期重训结果和长轨迹资源授权。 |

3090 批次中，QBC32 和 Core-set32 分别只有 1/5 和 2/5 的配对 AULC 优于 Hybrid。同状态诊断中，rank-2 集成的 QBC、IVR、EPIG 近似同序，Gradient-IVR 的条件概率表现较弱。它们可以按计划作为探索性采集目标检验重训效果，概率解释仍受[资格审查](POSTERIOR_QUALIFICATION.md)约束。A/B 推进要求使用同 seed 的归一化 AULC、终点 NRMSE、五 seed 的方向、局部条件响应和成本。阈值及并列顺序在 [FROZEN_CONFIG.json](FROZEN_CONFIG.json)。

A100 短窗完成后，长轨迹仍需中期配对和资源授权。下表用 Gradient-IVR 和有同后验证据的 Ensemble-IVR 说明两条高成本实验的资源数量。若最终推进的是其他方法，应重算费用。

| 条件候选 | 5 seed 主 fit | 额外成员 fit | 历史成本代理 |
| --- | ---: | ---: | ---: |
| Ensemble-IVR | 180 | 350，另复用 10 个已存在的 L333 辅助成员 | 约 9.4 GPU·小时，按 Hybrid 正式 CUDA 时长扣除公共主锚点和 L333 辅助 fit |
| Multi-output Gradient-IVR | 180 | 0 | 约 20.7 GPU·小时，按历史 CW 全网逐图成本替代，实际耗时待测 |

两项合计约 30.1 GPU·小时。若有两张等效 GPU 可持续并行，沿用历史实例价格每小时 6 元，理想下约 15.1 实例小时或 90 元。价格来自历史计算台账，实际租价、I/O、低利用率、选择实现差异和停机不在此估算内。未订购资源。

A100 入围判定绑定本次同卡验证和局部响应工件。[同卡判定](receipts/a100_stage_a/full/a100_screening_decision.json) · [五 seed 汇总](receipts/a100_stage_a/full/method_summary.csv)

Stage B 单独使用 L813–L909 验证曲线。五 seed 同卡 Hybrid 的 L909 平均验证 NRMSE 用作统一标签阈值。相对 Hybrid 的 AULC 和终点均值、至少 4/5 的 AULC 改善、验证局部响应和成本审计在训练前冻结。CW-LCMD 对照结果和计算开销同时纳入长轨迹决策。[冻结规则](A100_STAGE_B_CONFIG.json)
