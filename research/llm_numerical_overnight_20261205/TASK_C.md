# Task C 单点替换运行记录

五个共同 seed 从已封存 L333 出发，三臂各训练到 L365。A 为原 Current-U Gradient-IVR，B 替入旧 A7/M2 提出且保留科学理由的单行，C 在相同槽位替入确定性筛选的同轴对照。候选依据来自已有筛查，五个主批与十个替换批在新拟合前完成顺序封存。 [逐 seed 批次和旧证据](task_c_batches.json) · [原实验合同](../purellm_protocol_value_audit_20261205/pilot.md)

五个 B/C 均有严格 EA 对照。157、887、2357 的 B 对照来自 L333，6101 和 12203 的 B 对照来自保留的 B31，后一组的锚点标签属于待揭示实验结果。12203 依归档预先登记使用肟备选。B/C 共享同一保留锚，CUDA 代理风险损失相差约 0.02625 个百分点，B 与 C 的 latent 尾部改善程度不同，属于归因限制。

正式风险复算使用 V4 归档 CUDA bank，各候选的完整 B32 以原始选择器回放及低秩代数独立计算。latent 和固定化学几何尾部使用共同 L333 冻结筛查。GPU0 上通过全部五 seed 的 L333 开发推理资格检查，combined NRMSE 漂移均为 0。所有 L365 拟合使用新 GPU0 和原训练配置，旧 A 臂只提供选点。运行上限 15 次正式拟合，旧 CUDA bank 不计新增 bank，此任务没有 API 请求。

## 执行和恢复

GPFS 运行目录为 `/1/column_chromatography_prediction/llm_numerical_overnight_20261205/task_c`，入口为同目录的 `run_task_c_eit.sh`。启动器使用 GPU0 的共用物理锁，运行器另持任务锁。已有合法回执按散列验真后续跑。

```bash
d=/1/column_chromatography_prediction/llm_numerical_overnight_20261205/task_c
log=$(mktemp "$d/worker.XXXXXX.log")
setsid -f bash -c 'echo $$ > "$1/worker.pid"; exec bash "$1/run_task_c_eit.sh"' _ "$d" \
  </dev/null >>"$log" 2>&1
```

`qualification/seed_<seed>.json` 记录风险复算、严格对照与设备资格。每臂独立写入批次封存、32 个已授权 U 行的访问回执和模型拟合完成回执。开发集固定 416 行，端点尺度固定为该 seed 的 L333 总体标准差。 [运行器](task_c.py) · [启动器](run_task_c_eit.sh) · [结果和图表生成器](task_c_report.py)

## 完成结果

15/15 次新拟合正常封存。A、B、C 的等权 L365 NRMSE 分别为 0.691792、0.680648、0.683913。B 相对 A 平均降低 0.011144（1.61%），五个 seed 同向改善。B 相对 C 平均降低 0.003265，四个 seed 改善，157 上升 0.013677。B 相对 A 的标准化 L333–365 AULC 由 0.716388 降至 0.710816。

严格 EA 响应差值 MAE 相对 A 的五 seed 等权变化为 V1 −5.68%、V2 −4.14%。上样量差值 MAE 变化为 V1 −0.0107%、V2 +0.0051%。开发 NRMSE 和条件响应均通过原合同门槛。结果支持本组单点科学替换在短窗内具有局部学习价值。与确定性匹配对照的差异量级更小，且受到 157 的反向结果和 12203 的 latent 尾部不平衡限制。 [逐 seed 曲线](results/task_c/task_c_curves.csv) · [严格条件响应](results/task_c/task_c_condition_response.csv) · [机制图](results/task_c/task_c_mechanism.png) · [配对与门槛回执](results/task_c/task_c_summary.json)
