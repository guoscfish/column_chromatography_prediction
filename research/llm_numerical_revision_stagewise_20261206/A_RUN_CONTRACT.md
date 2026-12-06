# 新版 PureLLM 续跑与 L525 切换

两臂共享 Task D 科学 PureLLM 的 L333、L365、L397、L429，并共同推进至新版 L525。A1 从 L429 继续至 L653，每 seed 七个 B32，共 35 次新增主拟合和最多 35 份接受的科学方案。A2 从各 seed 实际封存的新版 L525 独立推进至 L653，每 seed 四个 B32，共 20 次新增主拟合、至多 20 个新梯度 bank 和零 API。五个 seed 为 157、887、2357、6101、12203。L525 固定用于复核历史切换发现。

## 状态与设备资格

- A1 复核原 Task D 科学 Prompt、程序散列、正式收据、物理 GPU、依赖包、QGeoGNN 训练代码与资格路由。通过原 V4 顺序转移回执重建原 L429 的有序 L/U，并复核最后已接受的科学方案、实际批次及 L429 M2。GPU 使用原 Task D GPU0 和共享物理锁。原代码及兼容入口可从基准提交 `47b6761b61df2c8faa504b3b755479bff0d70349` 获取。
- 原 Task D 的 L429 是终点，当时封存了实际权重与 M2。续跑入口从原 L397 科学状态、原已接受 B32、L429 真实已揭示标签及 L429 模型生成每轮决策需要的候选预测和科学状态，并进行同卡开发预测复核。这部分无需新增主拟合或 API。
- A1 沿用 Scientific Prompt、A7 分组候选、M2、原 L333 端点尺度及 416 行固定开发集。逻辑槽和 SSE 配置绑定原资格回执。每个正式科学方案最多有一次依据冻结校验诊断的修复。兼容处理沿用原 Task D 的公开 C 引用解析与授权稀疏假设槽展开。若已绑定的修复答卷漏写 `repair_id`，离线补入同一原请求的固定 ID，再执行原校验并保留回执。
- 各轮先封存最终有序 B32，随后通过臂内 label store 揭示并追加至 L，U 保持原相对顺序。主拟合从固定初始化开始，使用原训练 RNG 与超参数。候选包只包含本臂已揭示 O 和现有 U 的公开条件与预测。封存测试标签读取为零。

## L525 与数值分支

每个 seed 在实际 L525 拟合、预测和 M2 写入后发布独立 handoff，保存有序 L/U、已观测 V1/V2、有序选择历史、完整候选预测、开发预测、权重、M2、端点尺度及训练合同。Handoff 在工件散列写入后成立。A2 可逐 seed 启动，使用该 handoff 的数据与此后本臂选中的样本。A2 沿用 V4 Current-U Gradient-IVR，按当前 checkpoint 和当前有序 L/U 计算 q50 两输出 Jacobian、固定 512 维 CountSketch、当前 L 的 posterior 及当前 U 均匀参考的完整 B32。每轮缓存按完整源状态核对，保存在 A2 专用路径。

全程 Current-U 归档轨迹采用 V3 L813 封存逐轮表，包含 V1/V2 RMSE 和 checkpoint 散列。原 Task B 的完整横轴误差及 L525–653 权重散列与其逐点核对。归档设备与本轮 Task D GPU0 不同，按历史参照报告。Task D 的同期 A 至 L429 提供早段同卡参考。比较采用各 seed 的真实 combined NRMSE、每轮实际改善、V1/V2 RMSE 和开发集条件响应差值 MAE。L525–653 与 L333–653 的标准化 AULC 分别以预算宽度 128 和 320 除梯形面积，并保留全部五个计划配对及其缺轮情况。

## 恢复入口

部署覆盖层使用新研究模块和已核对 SHA 的原 `task_d.py`、`llm_protocol.py`、`SCIENTIFIC_PROMPT.md`、`fusion.py`、`resume_task_d.py`。GPFS 的 `source_task_d_20261206` 提供原输入与依赖，其同名研究代码早于正式合同，需由上述原合格版本优先加载。

计算入口从已回传回执推进。Mac 网关与桥接独立管理正式派发。追加请求位于 `a/outbox`，首发作业名为 `a-formal-B-<seed>-r<3…9>`，修复采用 `-repair` 后缀。

```bash
bash "$NEW_DEPLOY/research/llm_numerical_revision_stagewise_20261206/run_continuation_eit.sh" \
  "$GPFS" "$NEW_DEPLOY" "$TASK_D_DEPLOY" "$SAFE_DEADLINE_UNIX" both
```

参数 `stage` 只生成首个五 seed L429 请求，`pure` 运行 A1，`switch` 运行 A2，`both` 优先处理已返回的科学答卷，并在空窗运行就绪的数值步骤。可用 `continuation.py --mode stage/advance/switch --round ... --seeds ...` 恢复固定 seed 和预算。动态续租时第四个参数使用 GPFS 的 `compute_safe_deadline.unix` 绝对路径。核验租约后原子替换文件中的 Unix 秒数，协调器从下一步采用新截止时间。临近安全截点分别预留 150 秒和 480 秒，保留已封存的模型、候选和回执。

一次正式修复后的实质性科学拒绝须保留原请求和答复、修复请求和答复、失败诊断及最后有效模型。确认后可通过 `record_terminal_failure(run_path, seed, source_round)` 登记不可继续的 seed。传输故障保留原回执并等待获准的同路由恢复。A1 的终止 seed 若已封存 L525，其独立 A2 仍可继续。每臂保留全部五个计划 seed，若仅合格子集到达 L653，记录 `eligible_complete.json` 和 `PARTIAL`。

```bash
python -m research.llm_numerical_revision_stagewise_20261206.summarize_continuation \
  --run "$GPFS/llm_numerical_revision_stagewise_20261206/a" \
  --task-d "$GPFS/llm_numerical_overnight_20261205/task_d" \
  --historical "$ARCHIVED_TASK_B_L813" --output "$REPORT"
```

`--metrics-only` 可快速核对曲线与配对，`--numerical-v3` 可显式指定 V3 封存逐轮表。在 Mac 使用 `--collected` 指向已收回的 GPFS 汇总 CSV，再指定 `--api-journal` 可合并本地完整归档及 A1 实际计费和未结算预留。经核实的未解传输问题可在汇总中指定 `--unresolved-technical <seed>`，保留该 seed 的 A2 与计划配对，且不改动运行状态。GPU 时间和梯度 bank 复用信息取训练与选点回执。
