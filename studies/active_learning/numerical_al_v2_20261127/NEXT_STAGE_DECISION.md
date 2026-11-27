# 阶段推进决策

| 阶段 | 决策 | 可核对依据 |
| --- | --- | --- |
| A | **RUNNING** | 用户已授权 25 个窗口。新双 3090 五 seed 精确复现同卡历史对照，已在独立实例上启动。到期时间无法从 SSH 核验。 |
| B | **NO-GO / NOT RUN** | 缺少 Stage A 的五 seed 完整配对证据。固定起点是正式 Random L813，预算单独计算至 L909。 |
| C | **NO-GO / NOT RUN** | 缺少 A/B 的重训效能证据和单独资源授权。 |

资源释放后，优先用 **QBC32 和 Core-set32** 分解 Hybrid 的两个组件，再按冻结清单执行 Gradient-IVR、Ensemble-IVR 和 EMCM-MSE。当前 rank-2 集成中 QBC、IVR、EPIG 近似同序，Gradient-IVR 的条件概率表现较弱。它们可以按计划作为探索性采集目标检验重训效果，概率解释仍受[资格审查](POSTERIOR_QUALIFICATION.md)约束。A/B 推进要求使用同 seed 的归一化 AULC、终点 NRMSE、五 seed 的方向、局部条件响应和成本。阈值及并列顺序在 [FROZEN_CONFIG.json](FROZEN_CONFIG.json)。

长轨迹资源预估只列两个优先候选。**QBC32** 可直接检验 Hybrid 的收益有多少来自集成分歧。**Multi-output Gradient-IVR** 可检验目标风险贪心是否带来实质下游收益。两者各须先满足 A/B 的冻结推进规则；目前没有获得长轨迹资格。

| 条件候选 | 5 seed 主 fit | 额外成员 fit | 历史成本代理 |
| --- | ---: | ---: | ---: |
| QBC32 | 180 | 350，另复用 10 个已存在的 L333 辅助成员 | 约 9.4 GPU·小时，按 Hybrid 正式 CUDA 时长扣除公共主锚点和 L333 辅助 fit |
| Multi-output Gradient-IVR | 180 | 0 | 约 20.7 GPU·小时，按历史 CW 全网逐图成本替代，实际耗时待测 |

两项合计约 30.1 GPU·小时。若有两张等效 GPU 可持续并行，沿用历史实例价格每小时 6 元，理想下约 15.1 实例小时或 90 元。价格来自历史计算台账，实际租价、I/O、低利用率、选择实现差异和停机不在此估算内。未订购资源。
