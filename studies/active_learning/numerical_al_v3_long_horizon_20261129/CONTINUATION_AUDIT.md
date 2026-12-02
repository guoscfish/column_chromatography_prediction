# V3 续跑资格审计

远端正式检查已通过 30/30 条起点，包括 25 份 L429 和 5 份 L333。队列绑定 [远端正式准入回执](live_admission_receipt.json) 的 SHA-256 `ba9717a4ae650a72dea16789f7ba795937245e95c41eb734be9b593e21dc0a32`。

V3 的五条既有方法各自接入同一物理 A100 的 Stage A L429 末轮。Stage A 的末轮没有封存外发批次，续跑的第一批按各末轮自身权重及 L429/U2901 状态生成。Fixed Chemical Coverage 单独从共同 L333/U2997 起跑。历史 Stage B 的 Random L813 分叉不进入这些轨迹。

| 证据 | 分母 | 核查方式 |
| --- | ---: | --- |
| 正式 4g Row 划分 | 5/5 | split CSV SHA-256 与正式 CUDA source receipt 和 sequential split manifest 一致。每 seed 含 L333、U2997、validation 416、test 417，canonical 样本及分子身份匹配。测试部分只核对 ID。 |
| 共同 L333 checkpoint | 5/5 | 本地原归档中实际加载权重。checkpoint bytes、有序 L/U、tensor-state、固定初始化、训练配置和 L333 端点尺度与正式归档和 A100 Stage A 记录匹配。 |
| 自有 L429 的回执链 | 25/25 | 本地重放 100 份逐轮回执与 75 个 B32。三批按选择顺序追加至 L，并从 U 保持原顺序地移除。所有批次是互异的当前 U 子集。五条 Random 的前三个切片完全匹配从原 U0 生成的冻结 permutation。 |
| 自有 L429 的活跃 GPFS 文件 | 25/25 | 平台只读清点确认所有 checkpoint 可读，其实际 SHA-256 匹配对应方法及 seed 的 V2 回执。该清点单独证明实际字节存在，完整准入还需读取 tensor-state、训练与选点原件。 |

## 远端准入与标签边界

远端准入逐条核对 Stage A run/completed/round receipts 的字节，验证选择 CSV 的 canonical row、pool position、早期 L/U 顺序和所用 checkpoint。每种方法的过往已选标签仅在完成冻结选择校验后重放，用于复算原 fit 合同的训练、验证、预处理、顺序和标签哈希。主模型 fit 审计、实际训练 epoch、最早 validation NRMSE 最低 epoch 和预测文件按同一轮的密封回执校验。最终 checkpoint 再加载复算 tensor-state。共同 anchor 核对初始化、目标尺度和正式 split。执行期以同物理 UUID 和科学包版本作为硬门禁。

此前 Stage A 的 `hybrid-157` 来自经核验的同卡试跑。对应运行器在 `edcb4b2dd` 中可按 SHA-256 找到。源码差异仅涉及后来加入 Random 分支与 CW 恢复时的初始 checkpoint 软链处理，Hybrid 调用内没有变化。`states.py`、`gradients.py`、`posterior.py` 与 `numerical_selectors.py` 的 SHA-256 与 25 条目标轨迹记录一致。

跨硬件复训风险已有实测。Hybrid seed 157 使用相同历史 L333 权重、相同有序 B32 和相同初始化时，A100 与 RTX 3090 在 L365 的验证 NRMSE 相差 0.00889，超过冻结门槛 0.005。V3 仍锁定原 A100 SXM4 80 GB 的物理 UUID 和同版 CUDA 软件包。更换硬件或训练环境需按原冻结门槛完成同标签复训等适用核验。[V2 硬件回执](../numerical_al_v2_20261127/receipts/a100_stage_a/matched_l365_drift.json)

本地审计用历史 anchor 与 Git 回执，不产生 GPU 拟合。5 个 Fixed Chemical anchor 可从实际本地 checkpoint 校验，25 条 L429 均标记 `RECEIPTS_ONLY`，实物准入以另行生成的远端报告为准。平台清点覆盖了这 25 份 L429，因此无需为此次续跑重训。假如只有 L429 权重缺失而其余逐轮证据完整，每缺一份需要同卡独立复拟一次主模型并验证，不需要重新获取已经冻结的历史候选标签。若五种方法五 seed 都须从 L333 重建，最多额外 75 次主拟合，加上 Hybrid 在 L365 和 L397 的 20 次辅助拟合。其 L333 已封存的 10 份 Hybrid 辅助权重仍可在同状态验证后复用。

```bash
module=studies.active_learning.numerical_al_v3_long_horizon_20261129.admission
python -m "$module" --anchor-root "$HISTORICAL_TRAJECTORIES" \
  --output "$V3/local_admission.json"
python -m "$module" --anchor-root "$HISTORICAL_TRAJECTORIES" \
  --stage-a-root "$A100_STAGE_A" --gpu-uuid "$A100_UUID" \
  --output "$V3/admission.json"
```

`$A100_STAGE_A` 是含 `windows/<method>-<seed>/` 的已封存 A100 Stage A 目录。5 个正式 seed 都可单独复验。CPU 读取 checkpoint 时仍须使用与原 Stage A 一致的 CUDA 软件环境，且参数中的 GPU UUID 来自当前物理卡清点。

[本地逐轨迹准入回执](local_admission_receipt.json) · [V2 共同协议与历史分割](../numerical_al_v2_20261127/PROTOCOL_COMPATIBILITY.md) · [Stage A 的同卡合同](../numerical_al_v2_20261127/receipts/a100_stage_a/full/queue_contract.json) · [历史轮次 SHA-256](../numerical_al_v2_20261127/receipts/a100_stage_a/full/local_response/local_response_audit.json) · [准入程序](admission.py)
