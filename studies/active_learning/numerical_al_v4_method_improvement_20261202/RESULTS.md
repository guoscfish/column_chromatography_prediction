# Numerical Active Learning V4 阶段结果

2026-12-02 20:59（北京时间）封存快照。Phase 0 的方法实现、真实状态数值诊断、硬件资格和历史行为分析已完成。Phase A 持续运行，已经封存 seed 157 的四条 L365。Phase B 的十个 L813 起点全部通过有序状态和训练合同核对，已随 Phase D 加入同卡队列。[运行进度](PROGRESS.md) · [Phase B 起点回执](receipts/phase_b_anchor_preflight.json)

12 月 3 日归档时，最近一次取得的运行回执是 12 月 2 日 21:46 的 Phase A 28/120。逐轮结果和下表仍来自 20:59 的已导出快照。[状态和归档范围](PROGRESS.md)

## 首个配对 seed

| Seed | 方法 | L333 NRMSE | L365 NRMSE | L333–365 AULC |
|---:|---|---:|---:|---:|
| 157 | Fixed-U0 Gradient-IVR | 0.825872 | 0.718885 | 0.772379 |
| 157 | Current-U Gradient-IVR | 0.825872 | 0.718885 | 0.772379 |
| 157 | Latent-FL-Fixed | 0.825872 | 0.694112 | 0.759992 |
| 157 | Core-set | 0.825872 | 0.826428 | 0.826150 |

两条 IVR 的首个 refit tensor-state 完全一致。单 seed 首批仅提供实际训练通路证据。配对 AULC 和 Efficiency/Performance Go 以预注册五 seed 完整窗口及局部响应为准。图中标注 individual seeds 的线使用已封存的实际逐轮结果。

[逐轮与端点指标](results/per_round.csv) · [窗口及五 seed 汇总输出](results/seed_summary.csv) · [配对差值](results/paired_differences.csv) · [学习曲线](results/learning_curves.png) · [实际与单独运行成本](results/compute_cost.png) · [局部响应](results/validation_local_response.csv)

## 机制证据

Fixed-U0 的 B32 交集中位数由 L333/L525 的 32/32 降至 L1229 的 15/32。L1229 在固定 U0 目标下的风险中位数改善 0.250%，在当前 U 目标下恶化 0.197%。Latent-FL 在 Core-set 自有状态的平均 latent 距离中位数降低 8.00%，最大距离增加 65.07%。最终实现的等权 FL-U、FL-Fixed 50/50 状态有序 B32 完全一致，故 Phase A/B 保留一个 FL 版本即可区分平均覆盖与最大覆盖。[冻结状态诊断](FROZEN_STATE_DIAGNOSTICS.md)

七种方法的 1,260 个 B32 都有分子、化学、latent 和条件行为记录。PureLLM 五 seed 的 180 个接受批次包含已记录的外部修复。历史训练跨 RTX 3090 和两类 A100，行为比较以同一指标衡量，预测指标使用独立硬件标识。首批配对将用相同的 V4 A100 复拟。[PureLLM 行为分析](PURELLM_BEHAVIOR_ANALYSIS.md)

Phase A、B、D 完成后的完整逐轮、配对和图件由 GPFS 启动器写入 `analysis/GPU-96f867df-160e-9c31-0c4c-de29195f6d70/`。当前工作区 `results/` 保存上述阶段快照。Residual-aware 的独立概率资格、Phase C 和 Phase E 的实际训练效果待后续阶段证据。
