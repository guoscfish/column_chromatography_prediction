# Task B 分阶段试验执行与恢复

Task B 使用归档的 [L525 分阶段合同](TASK_B_STAGEWISE_CONTRACT.md)。五个 seed 在 L525 启动四臂，并逐预算节点推进。历史继续臂按原顺序回放历史 A7/M2 后缀，并在目标卡重新训练。该轨迹包含归档中记录的外部干预。Current-U 自有臂继承 V4 的 L525 状态，四臂从 L525 起所有新拟合都使用同一块卡。完整路径 AULC 保留各自真实的归档前缀。 [外部干预审计](../../reports/PURELLM_A7_EXTERNAL_INTERVENTION_AUDIT_20261130.md)

## L813 最终结果

同卡续租后于北京时间 11:28:35 完成 L813。五个 seed 的四臂各有九次新拟合，合计 180 次和 90 个新梯度 bank。桥接、新增 API 与测试标签读取均为零。台账与每个预算的 20 份训练回执一致。续租实际增加 22 次拟合和 11 个 bank，训练及开发验证 1224.29 秒，梯度提取 3419.77 秒。 [终点执行核验](results/task_b/L813_execution_receipt.json) · [实际计算台账](results/task_b/synchronized_compute.csv)

切换 IVR 的平均开发 NRMSE 为 0.35277，历史继续、切换 Random、自有 IVR 分别为 0.37156、0.44182、0.36075。L525–813 局部 AULC 对历史继续降低 0.01432（4/5 seed），对切换 Random 降低 0.04975（5/5）。L333–813 完整 AULC 对自有 IVR 降低 0.00819（4/5）。三组差值的描述性 95% 配对区间分别为 [−0.00544, 0.03409]、[0.01695, 0.08255] 和 [−0.00850, 0.02487]。 [完整配对](results/task_b/L813/paired_aulc.csv) · [五 seed 曲线](results/task_b/L813/learning_curves.png)

原合同的晋级门槛未通过。切换对历史继续的终点 NRMSE 按 seed 平均相对改善 4.52%，seed 2357 从 0.33715 升至 0.35254，恶化 4.57%，超过 3% 的最差 seed 护栏。PE/EA 的 V1、V2 严格响应差值 MAE 相对历史继续分别下降 12.79% 和 15.80%。上样量两端分别上升 2.27% 和 0.19%，均在 5% 护栏内。 [门槛核验](results/task_b/L813/decision.json) · [条件响应与覆盖图](results/task_b/L813/mechanisms.png)

## 本次运行绑定

- EIT GPFS 研究根 `/1/column_chromatography_prediction/llm_numerical_overnight_20261205`。Task B 输出为 `task_b`，封存输入为 `task_b_deploy_20261206/llm-numerical-task-b-inputs-20261206`。
- GPU1 物理 UUID `GPU-a3b6775f-7c5a-9fc9-30de-30fce1d2916b`。持久首段进程 PID/SID 1788，目标 L621。开跑时五个历史 L525 和五个数值 L525 权重全部通过当前卡的开发集预测资格。历史最大 combined NRMSE 差为 `5.66e-8`，数值五个差均为零。未发生桥接。
- 全路径上限为 180 次新主拟合、90 次梯度 bank、10 次必要桥接和零 API。当前卡与旧轨迹物理 UUID 不同，正式后缀重新计算梯度和拟合。首次 L621 的预期为 60 次新拟合与 30 次 bank。

## 首次租约截止及中间节点

北京时间 09:33:52，任务按安全余量在剩余数值步骤开始前进入 `PAUSED`。最后一个完整同步节点为 L749，共 140 次主拟合和 70 个新 bank。L781 已封存 18/20 个拟合，seed 12203 的切换 IVR 与切换 Random 尚未开始。全部保存工件共 158 次正式主拟合、79 个新 bank、零桥接、零新 API 和零测试标签读取。 [截止状态](results/task_b/latest_20261206T093354/status_snapshot.json) · [实际执行台账](results/task_b/last_sealed_compute.csv)

本地分析有完整的 L557 和 L589 五 seed 四臂结果。L589 的平均开发 NRMSE 为切换 IVR 0.42828、历史继续 0.43711、切换 Random 0.44694、自有 IVR 0.44247。L525–589 的平均 AULC 改善为对历史继续 0.00546（3/5 seed）以及对切换 Random 0.00592（4/5）。相对自有 IVR，L333–589 的平均完整 AULC 改善为 0.00440（3/5）。这些是 L813 合同完成前的阶段观察。

L589 切换 IVR 相对历史继续的严格 PE/EA 差值 MAE 分别下降 10.64%（V1）和 7.75%（V2），样品量差值 MAE 分别上升 1.20% 和 0.40%。两轴的五种子严格条件对合计各 546 与 163 对。五个自有 IVR L525 的新卡首批均与归档 32/32 同序。 [逐轮指标](results/task_b/cohort_L589/per_round.csv) · [配对 AULC](results/task_b/cohort_L589/paired_aulc.csv) · [机制图](results/task_b/cohort_L589/mechanisms.png)

| 五 seed 同步终点 | 切换 IVR NRMSE | 历史继续 NRMSE | 切换 Random NRMSE | 自有 IVR NRMSE | 切换对历史局部 AULC 改善 | 对 Random 局部 AULC 改善 | 对自有 IVR 完整 AULC 改善 |
|---|---:|---:|---:|---:|---:|---:|---:|
| L621 | 0.41137 | 0.42501 | 0.44488 | 0.42931 | 0.00739（3/5） | 0.01265（4/5） | 0.00569（4/5） |
| L717 | 0.36617 | 0.37504 | 0.43888 | 0.39085 | 0.01446（4/5） | 0.03629（5/5） | 0.00868（4/5） |
| L749 | 0.35936 | 0.37244 | 0.43222 | 0.36922 | 0.01396（4/5） | 0.04150（5/5） | 0.00934（4/5） |

L717 相对历史继续的局部平均收益超过 0.01，seed 12203 的终点 NRMSE 相对恶化 3.11%，略越过 3% 预算护栏。相对历史继续，严格 PE/EA 的 V1、V2 差值 MAE 从 1.977、3.411 mL 降至 1.795、3.149 mL，上样量两端的变化均在 5% 护栏内。L621 和 L717 分别完成 60、120 次新拟合及 30、60 次新梯度 bank，逐臂累积训练和梯度时间均按正式回执核对。全程新增 LLM 调用为零。 [L621 配对](results/task_b/L621/paired_aulc.csv) · [L717 配对](results/task_b/L717/paired_aulc.csv) · [L717 机制图](results/task_b/L717/mechanisms.png) · [同步节点实际计算台账](results/task_b/synchronized_compute.csv)

L749 时，切换 IVR 对两个共同起点对照均达到该节点的 0.01 局部 AULC 和至少四 seed 改善门槛。相对历史继续，平均终点 NRMSE 降低 3.70%，最差 seed 12203 恶化 1.88%。PE/EA 的 V1、V2 差值 MAE 由 1.954、3.403 mL 降至 1.788、3.096 mL。上样量由 1.127、1.751 mL 变为 1.132、1.751 mL。相对自有 IVR，L333–749 的全路径 AULC 平均降低 0.00934，四个 seed 改善。 [L749 逐轮指标](results/task_b/L749/per_round.csv) · [L749 配对](results/task_b/L749/paired_aulc.csv) · [五 seed 曲线](results/task_b/L749/learning_curves.png) · [机制图](results/task_b/L749/mechanisms.png)

续租后补齐了 L781。该节点切换 IVR 相对历史继续和 Random 的平均局部 AULC 分别降低 0.01399（4/5）和 0.04564（5/5），相对自有 IVR 的完整 AULC 降低 0.00876（4/5）。上样量 V1 的差值 MAE 此时相对历史继续上升 7.49%，终点 L813 收至 2.27%。 [L781 门槛核验](results/task_b/L781/decision.json)

## 恢复

续租入口 `42098` 的只读检查确认原物理 A100 仍为槽 1，驱动为 595.91.07。共享 GPFS 的 `fit_attempts` 和 `gradient_attempts` 分别有 158、79 个唯一条目，和封存结果一致。两条 seed 12203 待补路线的 L749 拟合已封存，其出站选择和揭示均未发生。剩余正式工作是补齐 L781 的 2 次主拟合及 1 个梯度 bank，再同步推进 L813 的 20 次主拟合及 10 个梯度 bank。

沿用原 GPFS、物理 UUID 与 `physical-gpu-1.lock`。续跑入口会检查包版本、输入清单、原 runner 散列和原预算上限。置换槽号时，应在核对旧作业退出后让新旧槽指向同一现有锁或同时持有两个独立锁。物理 UUID 变化时，原运行合同会拒绝恢复，需要先完成可核验的逐状态等价检验并登记设备合同；五个 L525 前向核验不足以复用当前晚期轨迹。续租调度取实际硬截止前 16 分钟作为保存截止，预计尚需约 90–100 分钟工作窗。

在同一 GPFS 项目的 `task_b/status.json` 核对最新预算、进程状态和错误，并检查仍在运行的工作进程。先确认之前的进程已退出和剩余租约，再由持久进程执行以下命令。`621` 恢复当前目标，`813` 继续完整合同。恢复入口复核原 runner 的 SHA-256，并补齐已经封存选择及揭示但尚未封存模型的拟合。

```bash
base=/1/column_chromatography_prediction
study="$base/llm_numerical_overnight_20261205"
code="$study/task_b_deploy_20261206/research/llm_numerical_overnight_20261205"
uuid=GPU-a3b6775f-7c5a-9fc9-30de-30fce1d2916b
target=621
log=$(mktemp "$study/task_b_L${target}.XXXXXX.log")
setsid bash "$code/run_task_b_eit.sh" "$base" 1 "$uuid" "$target" resume_task_b \
  </dev/null >"$log" 2>&1 &
```

若 L621 的 20 条轨迹均已封存且当前进程退出，可把恢复交给逐节点调度。平台 42086 的硬截止推算为 2026-12-06 北京时间 09:56:02，调度按 09:40 封存截止。每个预算节点结束确认 20 条拟合，再启动下一节点。临近截止的数值单步预留 480 秒，历史回放和随机单步预留 180 秒。剩余卡时不足时，最后完整节点及其后已封存的部分拟合均保留。

```bash
log=$(mktemp "$study/task_b_continuation.XXXXXX.log")
setsid bash "$code/continue_task_b_eit.sh" "$base" 1 "$uuid" '2026-12-06T09:40:00+08:00' \
  </dev/null >"$log" 2>&1 &
```

汇总从已封存的逐轮训练回执读取开发指标，生成各 seed 的曲线、有完整配对的 AULC、固定化学分布覆盖、严格条件差值误差和共同 L525 的完整批量代理风险。续跑在 GPFS `task_b_analyses/L<预算>` 发布每个同步节点的 CPU 汇总。退出时发布 `task_b_analyses/latest_*`，包括最近完整节点之后已封存的部分拟合。每份快照附 `status_snapshot.json`。可指定 `--metrics-only` 快速检查曲线。脚本和用法见 [汇总入口](summarize_task_b.py) 与 [执行入口](task_b.py)。
