# Random 与 Numerical Hybrid32 五 seed 续跑

统计截至 2026-11-25T23:18:31+08:00。Random 到 L1485 的 seed 为 5/5，Numerical Hybrid32 为 5/5。

| 方法 | 历史验证点 | 新验证点 | L1485 seed |
| --- | ---: | ---: | ---: |
| Random | 110 | 75 | 5/5 |
| Numerical Hybrid | 110 | 75 | 5/5 |
| CW-LCMD | 185 | 0 | 5/5 |
| Free LLM | 185 | 0 | 5/5 |

Random 和 Numerical Hybrid 的 L333–L1005 来自主线 sequential B32。L1037 起逐点标记新训练。CW-LCMD 取 11 月 16 日发布的 CW-gradient LCMD；Free LLM 取 11 月 12 日发布的 CW-visible Sol 6.1/xhigh Free32。
两条对照的每个点均核对原始 fit audit 和 checkpoint 中的 split、预处理、训练配置及初始化。

## 阶段指标

NRMSE 和归一化 AULC 均越低越好。AULC 使用原始验证曲线的梯形积分除以预算跨度。空白指标表示该方法在相应窗口尚缺完整的固定五 seed 曲线。

| 方法 | NRMSE L1005 | NRMSE L1453 | NRMSE L1485 | AULC 至 L1005 | AULC 至 L1453 | AULC 至 L1485 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 0.51394 | 0.44491 | 0.44861 | 0.61474 | 0.55863 | 0.55552 |
| Numerical Hybrid | 0.35192 | 0.34103 | 0.34219 | 0.43842 | 0.40286 | 0.40116 |
| CW-LCMD | 0.35488 | 0.33782 | 0.33906 | 0.45064 | 0.40845 | 0.40650 |
| Free LLM | 0.37875 | 0.32124 | 0.32270 | 0.53288 | 0.45797 | 0.45419 |

四方法严格配对的共同窗口为 **L333–L1485**。CW-LCMD 与 Free LLM 两条已发布曲线可单独严格配对至 L1485。两两比较及缺失窗口见 `paired_summary.csv`，差值按 A 减 B。

## 续跑进度

| 方法 | Seed | 已验收预算 | 运行状态 | 中断原因 |
| --- | ---: | ---: | --- | --- |
| Random | 157 | 1485 | complete | — |
| Random | 887 | 1485 | complete | — |
| Random | 2357 | 1485 | complete | — |
| Random | 6101 | 1485 | complete | — |
| Random | 12203 | 1485 | complete | — |
| Numerical Hybrid | 157 | 1485 | complete | — |
| Numerical Hybrid | 887 | 1485 | complete | — |
| Numerical Hybrid | 2357 | 1485 | complete | — |
| Numerical Hybrid | 6101 | 1485 | complete | — |
| Numerical Hybrid | 12203 | 1485 | complete | — |

Random 157 首次训练 L1037 后，历史预算登记拒绝写入续跑记录。续跑入口已登记 L1485 预算序列，保留该 fit 的原始 checkpoint、预测及审计。

## 结果解读

L1005 的 Hybrid 五 seed 均值比 Random 低 0.16202。L333–L1005 的 AULC 差为 0.17632。
L1485 终点 NRMSE 从低到高为 Free LLM、CW-LCMD、Numerical Hybrid、Random。L333–L1485 AULC 从低到高为 Numerical Hybrid、CW-LCMD、Free LLM、Random。

## 汇报口径

PPT 的四方法配对表使用 L333–L1485 内的 NRMSE 和 AULC。不同终点的曲线可以同轴展示，各方法画到其五 seed 共同完成的预算。长窗阶段统计使用 `ppt_summary_table.csv` 中已有值，缺值保留。
