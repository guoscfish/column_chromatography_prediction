# 柱色谱主动学习 V3

Row 4g 协议，五个固定种子，L333 起点，连续 B32。Random、Hybrid K3、CW-LCMD、Gradient-IVR 和 Core-set 从各自 A100 Stage A L429 延续。Fixed Chemical Coverage 从公用 L333 起步。第一阶段统一到 L813，审查后才继续到 L1005。[冻结配置](FROZEN_CONFIG.json)

用户于 2026 年 12 月 1 日授权从 L1005 续跑至 L1485。六种方法的 30 条轨迹已到达 L1485，最终核验已通过。[L813 报告](reports/sealed_L813/handoff_report_receipt.json) · [L1005 报告](reports/sealed_L1005/handoff_report_receipt.json) · [L1485 正式结果](reports/sealed_L1485/RESULTS.md) · [学习曲线](reports/sealed_L1485/curves.png)

- [运行进度](PROGRESS.md) · [计算计划](COMPUTE_PLAN.md) · [计算台账](COMPUTE_LEDGER.json)
- [续跑资格](CONTINUATION_AUDIT.md) · [实现审计](IMPLEMENTATION_AUDIT.md)
- [固定化学覆盖](FIXED_CHEMICAL_DIAGNOSTICS.md) · [机制分析](MECHANISM_ANALYSIS.md)
- [结果](RESULTS.md) · [PureLLM 状态](PURELLM_STATUS.md) · [后续决定](NEXT_STAGE_DECISION.md)

## 复现与续跑

在保留历史 CUDA adapter 的同一软件环境执行。从 GPFS 指定历史 `trajectories` 根、原 A100 `stage_a_same_card` 根，以及按实际物理 GPU UUID 区分且包含 `physical-gpu-0.lock` 的锁目录。使用同一物理卡的程序应使用同一锁目录。V3 的控制目录和轨迹目录必须独立于这些归档。发布包由 `build_release` 写出，解包后用原环境和固定依赖检查摘要。使用已验证的发布包与同一 V3 输出目录恢复。

```bash
module=studies.active_learning.numerical_al_v3_long_horizon_20261129
python -m "$module.admission" --anchor-root "$ANCHORS" --stage-a-root "$STAGE_A" \
  --gpu-uuid "$A100_UUID" --output "$ADMISSION"
python -m "$module.supervise" --admission "$ADMISSION" --control "$CONTROL" \
  --gpu 0 --lease-root "$SHARED_LEASE" --anchor-root "$ANCHORS" --stage-a "$STAGE_A" \
  --output "$V3_TRAJECTORIES" --target 813
python -m "$module.summarize" --run-root "$V3_TRAJECTORIES" --output "$V3_ANALYSIS"
```

固定 `CUDA_VISIBLE_DEVICES` 由运行器按物理 UUID 设置。队列遇到其他计算上下文或共享锁占用时释放本进程并等待。首个 CUDA 拟合同时计入 375 次主拟合预算。已执行的全轮分别保存 checkpoint、训练历史、有序 L/U、验证预测、latent、选点、标签揭示和成本回执。启动 L1005 时使用同一轨迹目录、独立控制目录和 L813 审查回执。基础 `supervise` 入口处理 L813 和 L1005，`extension_pipeline` 入口通过单独授权回执处理 L1485。[L1485 授权回执](reports/evidence/extension_authorization.json)

已有 L813 作业时，可通过单独的交接进程完成后续阶段。交接需要 30 条 L813 终点回执，对有序 L/U、标签揭示、指标、机制和算力进行验收。Phase 1 的报告和续跑批准回执封存于 `sealed_L813/`，L1005 的报告单独封存于 `sealed_L1005/`。

```bash
python -m "$module.handoff" --admission "$ADMISSION" --phase-one-control "$CONTROL" \
  --phase-two-control "$CONTROL_L1005" --control "$HANDOFF" --gpu 0 \
  --lease-root "$SHARED_LEASE" --anchor-root "$ANCHORS" --stage-a "$STAGE_A" \
  --output "$V3_TRAJECTORIES"
```
