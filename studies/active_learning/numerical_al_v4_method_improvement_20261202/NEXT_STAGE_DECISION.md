# 阶段决定

Phase A、B、D 已在同一块 A100 完成。五组数值配对均未达到冻结的性能或效率推进标准。Phase C（Residual-aware 或 Fusion）和 Phase E 继续 Hold。五个 PureLLM 首批重放提供 L333–365 的同卡证据。[完整结果](RESULTS.md) · [九组封存复核](supplement/phase_review.json) · [冻结推进标准](FROZEN_CONFIG.json)

## 封存前制定的复核方案

本轮只读复核时，Phase A 在原 A100 上运行，Phase B 与 D 沿用原队列。补充诊断使用历史工件与 CPU，现有批次、预算和推进门槛沿用冻结配置。

| 证据 | 复核范围 |
|---|---|
| Phase A | 在 L333–525 内按 seed 配对 Fixed-U0 与 Current-U IVR，以及 FL 与 Core-set。读取 AULC、终点 V1/V2 RMSE 和 NRMSE、已注册的局部响应与效率指标。 |
| Phase B | 在 L813–909 内按同一来源状态分别复核 IVR-origin 和 Core-set-origin。第一个 B32 来自共同冻结状态，后续模型已按各自选择演进。首批机制结果与整个配对分叉的效能分别报告。 |
| Phase D | 对五 seed 的 L333 共同 checkpoint、ordered L/U 和物理 GPU 核对后，用实际重放的 PureLLM L365 与 Phase A 同卡 L365 配对。纯历史的后续学习曲线用于行为分析。 |
| Phase C / E | Hold。只有完整 A/B/D 封存证据与 PureLLM 个案分析共同支持具体改进时，才复核既有门槛并形成书面决定。 |

平均覆盖的验证以 5 个 seed 的完整配对轨迹为单位。覆盖半径、阶段短窗、单 seed 或子组的方向可解释机制。最终效能依据预注册的配对 AULC、终点与局部响应；应同时列出 V1/V2 以发现两端点方向不一致。胜 seed 数和值域一并报告，连续预算点仅用于同一轨迹的学习曲线。若改善均值半径却恶化稀有支持或局部响应，完整配对报告应明确这项交换。

[封存前的准备度和原推进阈值](supplement/phase_review_in_progress_20261202.json) 由本地只读脚本生成。完整评估需要同步已有的 `phase_{A,B,D}/{contract,status,complete}.json`、每个 `rounds/<route>/source.json` 及生产汇总 `per_round.csv`、`validation_local_response.csv`。它核查完整预算、终点回执、共同的 L/U、checkpoint、训练上下文和物理 GPU，再输出窗口比较。

```text
python supplement_phase_review.py --run-snapshot <local_run> --analysis <local_tables> --output supplement/phase_review.json
```

如果完整 Phase B 在原推进规则下仍缺乏区分 Fixed-U0 与 Current-U 的效能证据，L1229–1325 后期匹配分叉可单独评审。该方案使用五个同源状态、两臂和三个 B32，预算为 30 次主拟合及 20–25 次新 Jacobian 提取，取决于五个起点的历史梯度能否按原合同复用。当前只留方案和计算估计。[后期配对方案](FIXED_REFERENCE_IVR_MECHANISM.md)

PureLLM 的完整回放支持把已核验的同分子条件对、上一批反馈的指向性和覆盖尾部保留为待检验的特征。控制轮前难度、seed、阶段和记录的 GPU 类型后，B、C 类案例仍同时存在，严格对数量也无法筛出有效批次。若后续考虑约束，先用代码校验条件轴、单位、canonical 身份和证据可见性，再检验是否需要给覆盖与高风险区域留预算。这一观察没有改变当前 Phase C/E 的 Hold。[完整案例和修复路径](PURELLM_LONGITUDINAL_MECHANISM.md)
