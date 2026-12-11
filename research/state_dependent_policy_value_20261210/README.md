# 状态依赖的策略选择价值与代理可靠性

2026-12-10 启动，以已有真实 B32 重训、开发指标与封存回执完成的 CPU 离线研究。研究问题是固定策略还有多少可分配给逐状态决策的空间，以及是否有可信的选前信号支持分配。

| 交付 | 内容 |
|---|---|
| [FINAL_DECISION.md](FINAL_DECISION.md) | 六项科研判断与最小判别实验 |
| [PROJECT_STATUS.md](PROJECT_STATUS.md) · [EVIDENCE.md](EVIDENCE.md) | 项目、平台、分母、已有分析与归档线索 |
| [MENU_VALUE.md](MENU_VALUE.md) | Oracle 对 Current-U、PureLLM、最佳固定臂和两策略限制的估计 |
| [SIGNAL_RELIABILITY.md](SIGNAL_RELIABILITY.md) | IVR vs LLM、F vs E 和排序一致性的输入时间、资格及检验 |
| [HORIZON.md](HORIZON.md) | L525 固定分叉端点、AULC、赢家反转和反向缺口 |
| [Task E 正式终态](task_e_results/task_e_run_completion.json) · [优化重复分析](task_e_results/optimization_repeats.csv) | 回收同构 12 臂 × 五 seed × 三阶段的 180 次真实既有重训，以及 24 次已完成的优化敏感性重复 |

主要复算产物为 [逐臂及批次证据](menu_results/arm_ledger.csv)、[逐状态 Oracle 差与赢家](menu_results/per_state.csv)、[按菜单汇总](menu_results/menu_summary.csv)、[逐 seed 贡献](menu_results/seed_contributions.csv)、[留一敏感性](menu_results/leave_one_seed_out.csv)、[选前信号配对表](signal_paired_states.csv) 和 [L525 逐 seed 反转](horizon_paired.csv)。

## 重放

从仓库根目录使用已具备 NumPy、SciPy、pandas 和 Matplotlib 的 Python 环境运行。菜单分析使用公开 ID、有序索引、选点和训练回执、已经导出的开发指标。Task E 的紧凑回执和无标签索引已随目录保存。完整原始分片若另有只读挂载，可为菜单脚本重复传入 `--task-e-shard <archive>`，由原版 CPU 回执分析入口核对完整状态封存。

```bash
MPLBACKEND=Agg PYTHONPATH=. python -B research/state_dependent_policy_value_20261210/analyze_horizon.py
MPLBACKEND=Agg PYTHONPATH=. python -B research/state_dependent_policy_value_20261210/analyze_menus.py
MPLBACKEND=Agg PYTHONPATH=. python -B research/state_dependent_policy_value_20261210/analyze_signals.py --plot --verified-task-e-batches research/state_dependent_policy_value_20261210/task_e_results/batches.csv
python -B research/state_dependent_policy_value_20261210/verify_scientific_progress.py
```

本轮的选择空间使用 Combined NRMSE 绝对变化。更小的 NRMSE 和局部 AULC 表示开发支持上更好的结果。Oracle、最优固定臂和匹配统计均为历史开发诊断。重放程序没有训练入口、API 调用或封存测试标签输入。
