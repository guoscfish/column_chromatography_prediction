# Task B3 在 IDT 独立调度

`ensemble_early` 在五个共享 L333 起点运行到 L525，共 90 次主拟合、105 个预算点。`ensemble_middle` 从五条封存 Random 路线的 L813 分叉运行到 L909，共 45 次主拟合、60 个预算点。每个 seed 在一个窗口内把 K3、K5、K10 留在同一张合格卡。可按窗口或互不重叠的 seed 集合调度。若有多张空闲卡，早段可分为 `157 887 2357` 和 `6101 12203`；中段单独调度，同一状态可按完整成员前缀复用委员会计算。

早段只需共同 Random L333 锚点和 Stage A 队列合同，命令仍要求 `--v3` 路径。中段另需 Stage A Random 已封存输入、V3 Phase 1 完成回执及对应 Random 状态至 L813。每张 A800 必须先通过已有五 seed 资格并持有对应物理 UUID 的租约。每个分片使用独立输出和可恢复委员会缓存。当某个窗口已封存分片合同，恢复沿用同设备、同路径和同 seed 列表。EIAS 上原定的 B3 排队应与 IDT 已分配分片去重。

```sh
python -m studies.active_learning.numerical_al_v5_comprehensive_20261209.run_ensemble_fusion \
  --phase ensemble_early --seeds 157 887 2357 \
  --v3 <IDT-V3-root> --stage-a <IDT-Stage-A-root> --anchor-root <IDT-anchor-root> \
  --gpu <idle-qualified-slot> --lease-file <original-UUID-lease> \
  --hardware-parity <UUID-parity-json> --parity-source <verified-qualification-source> \
  --output <new-shard-base> --committee-cache <persistent-device-cache>
```

## 封存汇总和跨区发布

每个窗口单独核对五 seed、完整 K3/K5/K10、每个分片的终止回执与每张卡的原始资格。汇总在 IDT 读取封存的批次、验证预测和拟合工件，生成正式配对 AULC、终点、首次达阈值预算、委员会秩和辅助成本。同状态的 B32 只在完整委员会状态散列相同时比较。`--geometry` 可在既有开发支持上复算严格响应和覆盖。两类分析均使用已有封存结果，正式测试保持封存。[发布入口](publish_ensemble_b3.py)

```sh
python -m studies.active_learning.numerical_al_v5_comprehensive_20261209.publish_ensemble_b3 \
  --phase ensemble_early \
  --shard <first-shard-base>/ensemble_early --shard <second-shard-base>/ensemble_early \
  --parity <first-card-hardware-parity.json> --parity <second-card-hardware-parity.json> \
  --parity-source <verified-qualification-source> --output <IDT-run>/publish/ensemble_early
```

发布目录使用现有 relay 的 `manifest.sha256` 和 `idt_complete.json` 格式。将 `ensemble_early`、`ensemble_middle` 加入跨区 relay 的显式阶段清单即可同步。每个窗口只传已校验的报告，原始模型和委员会缓存保存在 IDT。
