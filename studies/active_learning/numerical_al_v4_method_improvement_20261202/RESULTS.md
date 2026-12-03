# Numerical Active Learning V4 阶段结果

12 月 3 日，EIT 的同一块 A100 完成了 Phase A、B、D 全部 200 次新拟合。三个阶段共享五个固定 seed，包含 50 条轨迹、250 个开发集观测状态和 2,500 条局部响应记录。生产汇总提供 25 行逐 seed 配对结果，封存复核另给出 4 组 PureLLM 首批与 Phase A 的同起点比较。[逐轮指标](results/per_round.csv) · [轨迹汇总](results/seed_summary.csv) · [逐 seed 配对](results/paired_differences.csv) · [开发集局部响应](results/validation_local_response.csv)

## 五个 seed 的配对结果

Phase A 比较 L333–525，Phase B 比较 L813–909，Phase D 从共同 L333 起点重放五个已封存的 PureLLM B32 至 L365。AULC 改善为正表示方法的平均 AULC 更低；终点 NRMSE 变化为负表示方法误差更低。耗时节省按各方法独立运行的估算计算，Phase D 仅计入首批重放拟合，缺少相应历史 LLM 耗时。

| 阶段 | 起点 | 方法 | 对照 | AULC 改善 | AULC 胜出 | 终点 NRMSE 变化 | 耗时节省 |
|---|---|---|---|---:|---:|---:|---:|
| A | 共同 | Fixed-U0 IVR | Current-U IVR | -0.37% | 2/5 | +0.78% | +0.05% |
| A | 共同 | Latent-FL-Fixed | Core-set | -6.14% | 2/5 | +6.36% | +1.79% |
| B | IVR | Fixed-U0 IVR | Current-U IVR | -0.37% | 2/5 | +3.07% | +0.17% |
| B | IVR | Latent-FL-Fixed | Current-U IVR | +0.18% | 3/5 | +1.22% | +83.75% |
| B | Core-set | Latent-FL-Fixed | Core-set | -0.07% | 2/5 | +1.11% | +5.71% |
| D | 共同 | PureLLM 首批重放 | Current-U IVR | +2.89% | 4/5 | -5.98% | — |
| D | 共同 | PureLLM 首批重放 | Core-set | +3.40% | 5/5 | -7.01% | — |
| D | 共同 | PureLLM 首批重放 | Fixed-U0 IVR | +2.89% | 4/5 | -5.98% | — |
| D | 共同 | PureLLM 首批重放 | Latent-FL-Fixed | +3.32% | 4/5 | -6.85% | — |

Phase A 的两个新方法和 Phase B 的三个配对均未达到冻结的 Performance Go 或 Efficiency Go 全部门槛。Phase B 在 IVR 起点使用 FL 的独立运行时间节省 83.75%，同时平均终点 NRMSE 增加 1.22%，超过 1% 的终点上限。Phase D 的 PureLLM 首批重放相对四个对照均取得更低的五 seed 平均 L365 NRMSE；这次同卡重放的最远预算为 L365。[逐 seed、两端点和局部响应复核](supplement/phase_review.json) · [冻结标准](FROZEN_CONFIG.json) · [学习曲线](results/learning_curves.png) · [计算成本](results/compute_cost.png)

## 机制证据

Fixed-U0 的 B32 交集中位数由 L333/L525 的 32/32 降至 L1229 的 15/32。L1229 在固定 U0 目标下的风险中位数改善 0.250%，在当前 U 目标下恶化 0.197%。Latent-FL 在 Core-set 自有状态的平均 latent 距离中位数降低 8.00%，最大距离增加 65.07%。最终实现的等权 FL-U、FL-Fixed 50/50 状态有序 B32 完全一致，故 Phase A/B 保留一个 FL 版本即可区分平均覆盖与最大覆盖。[冻结状态诊断](FROZEN_STATE_DIAGNOSTICS.md)

七种方法的 1,260 个 B32 都有分子、化学、latent 和条件行为记录。PureLLM 五 seed 的 180 个接受批次包含已记录的外部修复。历史训练跨 RTX 3090 和两类 A100，行为比较以同一指标衡量，预测指标使用独立硬件标识。Phase D 已在同一块 V4 A100 完成五个真实首批的配对复拟。[PureLLM 行为分析](PURELLM_BEHAVIOR_ANALYSIS.md)

## 逐轮预测、选样明细与训练记录

[平台原始输出压缩包](results/round_outputs.tar.gz)保留 GPFS 中的相对路径，含 250 份验证索引、250 份验证预测、各 200 份 B32 选样表、选中样本预测和选样合同，另有各 200 份拟合审计、训练曲线和计时，以及各 150 份选样分数轨迹与候选单项分数表。2,000 个文件已逐一与计算平台的 SHA-256 核对。[逐文件校验清单](results/round_outputs.SHA256SUMS)

从研究目录运行下列命令可将文件解压到临时目录并复核。

```bash
v4_verify_dir=$(mktemp -d)
tar -xzf results/round_outputs.tar.gz -C "$v4_verify_dir"
(cd "$v4_verify_dir" && shasum -a 256 -c -) < results/round_outputs.SHA256SUMS
```

[逐样本验证预测和 L/U 索引](results/sample_predictions_and_indices.tar.gz) 包含 200 次新拟合各 416 行的原始验证预测表，以及全部 250 个状态的已标注和未标注索引。解包后运行 `shasum -a 256 -c SHA256SUMS` 可核对全部 700 个文件。
