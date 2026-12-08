# Frozen linearization 对照

可复查的起点为 seed 157 的 V4 L333 公共 checkpoint 和历史 A7/M2 L525 checkpoint。每个状态取两个已经执行的 B32。L333 使用 Current-U IVR 和 PureLLM replay，L525 使用历史来源接入 IVR 及历史继续 replay。两个来源均以原始有序 L/U、checkpoint 散列、所选 B32、揭示回执、原 full retrain 的逐行开发预测相互核验。

## 冻结修订

旧配置的同 L 对照从原始模型初始化，并将训练 RNG 加一。这估计的是从头重复训练的漂移。本轮科学问题要求测量继续优化造成的变化，因而用同源 checkpoint、同训练 RNG 和重置 Adam 的 L-only continuation。四个加标签臂也从同源 checkpoint、同 RNG 和重置 Adam 开始，训练始终使用原目标、学习率、验证早停和最大步数合同。各臂实际最佳 epoch 可能不同，需在分析中列明。每个起点只有一次 L-only continuation，其漂移可以辅助解释同状态结果，无法估计重训方差。

主实验上限为四个 B32 warm-start 和两个同 L 对照，共六次拟合。单一目标物理卡使用冻结的源 checkpoint 和四个归档 full retrain 的开发 q50 前向回放，并单独记录一次 seed 157 L365 的训练兼容性重演。GPU 重演的资格仅用于本 pilot 的两个起点。

## 已有逐样本结果

从旧台账去掉五组 L333 重复的 Fixed-U 批次与一个重合的 Task D 批次，保留 24 个不同的状态及批次。L333 公共状态的 20 个 B32 中位数如下。最优缩放使用同一批 full retrain 结果做事后拟合。

| 端点 | 完整重训更新 RMS（mL） | 线性更新 RMS（mL） | 更新方向余弦 | 逐样本符号一致率 | 事后最优标量 |
|---|---:|---:|---:|---:|---:|
| V1 | 2.96 | 4.42 | 0.350 | 53.25% | 0.195 |
| V2 | 5.68 | 8.29 | 0.379 | 52.76% | 0.250 |

原代理更新幅度偏高，且逐行符号预测接近机会水平。即使应用最优标量，逐行更新仍有方向误差。历史 PureLLM L525 已有 IVR 批次的方向余弦为 0.560/0.511，IVR 自有 L525 的一批为 0.201/0.484。这两条观察同时改变模型来源和 B32。事后缩放用于诊断。[逐案例档案分析](archived_linearization/archived_update_directions.csv)

## 六次真实拟合

A100 GPU `GPU-b7680d2c-434f-c1a3-1272-a875a0e2025f` 上完成 6/6 次正式 pilot 拟合，另执行一次 L365 对照回放。六个已有 checkpoint 的开发 q50 逐行最大偏差均为 0 mL。训练资格回放的 tensor-state hash 与历史对应模型一致。整次运行 276.27 秒，API 调用与测试标签访问均为零。[完成回执](pilot_results/receipts/completed.json) · [前向资格](pilot_results/receipts/forward_parity.json) · [训练资格](pilot_results/receipts/training_parity.json)

A 是线性条件化，B 是新增 B32 的 warm-start，C 是原 full retrain。每个误差在固定 L333 尺度下合并两端点。

| 起点与 B32 | A 对 B 更新差 | A 对 C 更新差 | 零更新对 B / C | 同 L 继续训练漂移 |
|---|---:|---:|---:|---:|
| L333 Current-U | 0.6722 | 0.6522 | 0.5619 / 0.5224 | 0.2923 |
| L333 PureLLM replay | 1.2211 | 1.2040 | 0.5906 / 0.6116 | 0.2923 |
| L525 handoff IVR | 0.2791 | 0.2789 | 0.2938 / 0.2871 | 0.2097 |
| L525 historical replay | 0.3775 | 0.3681 | 0.3166 / 0.3094 | 0.2097 |

四组线性更新都略接近完整重训。线性只在 L525 handoff IVR 优于零更新，并且对 warm-start 与 full retrain 的结果一致。扣除同 L 继续训练漂移后，线性对 warm-start 的差为 0.6890、1.2633、0.3152、0.3962。三个批次的线性误差大于零更新，不能仅归因于完整重训跨出了原局部区域。这些对照更支持检查局部函数迁移、条件化残差的幅度和似然。L525 handoff 的更新预测小幅改善仍伴随开发预测误差恶化。[配对误差图](pilot_results/pilot_update_comparison.png) · [更新对照与 NRMSE](pilot_results/pilot_comparisons.csv) · [逐行预测](pilot_results/pilot_development_predictions.csv.gz)

| 起点与 B32 | 原状态 | 线性更新 | Warm-start | 完整重训 |
|---|---:|---:|---:|---:|
| L333 Current-U | 0.82587 | 0.85909 | 0.69981 | 0.71889 |
| L333 PureLLM replay | 0.82587 | 1.35741 | 0.69145 | 0.72110 |
| L525 handoff IVR | 0.50474 | 0.54533 | 0.48459 | 0.50557 |
| L525 historical replay | 0.50474 | 0.59210 | 0.45763 | 0.50371 |

四组 warm-start 的开发 NRMSE 低于配对 full retrain。评估使用同一 416 行早停支持。L333 的两个 B32 在 warm-start 与 full retrain 下排序发生反转。两个 L333 warm-start 分别在第 89、77 epoch 选中最佳参数，L525 分别在第 101、135 epoch 选中。同 L 的最佳点在第 46、253 epoch，所有训练均在最佳点后 100 epoch 停止。一组继续训练为单次漂移参考。当前结果限定 seed 157 及两个不同来源状态，正式选择训练方式还需真实跨 seed 验证。[分端点方向与误差](pilot_results/pilot_update_directions.csv) · [物理区域](pilot_results/pilot_update_regions.csv) · [严格差值汇总](pilot_results/pilot_strict_contrast_summary.csv) · [GPU 入口](pilot.py) · [离线分析入口](linearization.py)

两组 L525 warm-start 的严格上样量差值误差均下降。历史 replay 的 V1/V2 由 2.234/3.498 mL 降至 1.695/2.688 mL。L333 PureLLM replay 的 warm-start 改善了全局 NRMSE，其 V1 严格上样量差值误差却由 1.982 mL 升至 2.169 mL。物理轴与全局评价应并列报告。每组均在同一开发集上对 76 个严格样品量对比较，也单列了 68 个严格 PE/EA 对。[严格条件对误差汇总](pilot_results/pilot_strict_contrast_summary.csv)

## 训练后的梯度表征漂移

冻结每个起点的 16 L、64 U 的 X-only 样本作为共同支撑，复算源模型与所有新模型的同映射 q50 核。表中前十特征子空间重合为两个正交基交叉矩阵的 Frobenius 范数平方除以 10。估计只使用原状态选前的 X 和各模型权重。

| 起点 | 训练方式 | Centered kernel alignment | 前十特征子空间重合 | 原 acquisition 前十重合 |
|---|---|---:|---:|---:|
| L333 | 同 L | 0.751 | 0.645 | 3/10 |
| L333 | Current-U B32 warm-start | 0.616 | 0.682 | 5/10 |
| L333 | PureLLM B32 warm-start | 0.637 | 0.595 | 3/10 |
| L525 | 同 L | 0.713 | 0.696 | 7/10 |
| L525 | Handoff IVR B32 warm-start | 0.669 | 0.664 | 7/10 |
| L525 | Historical replay B32 warm-start | 0.814 | 0.670 | 7/10 |

两次不新增数据的继续训练也改变原核和采集排序。表征漂移可在保持同一起点权重初始化或同一 L 的情况下发生。配对设计为后续区分优化漂移和新增条件支持提供同状态对照。[核审计结果](pilot_results/kernel_drift.json) · [复现入口](kernel_drift.py)

## 复现离线对照

发布的回执目录包含四组原 GPU 预测矩阵与有序的开发行索引。可在仓库根用上一轮冻结的 Jacobian 重算统计。

```bash
track=research/scientific_active_learning_agent_20261207/track_a_numerical
jacobians=research/model_misspecification_scientific_al_20261207/results/dev_jacobians
python -m research.scientific_active_learning_agent_20261207.track_a_numerical.linearization \
  --pilot "$track/pilot_results/receipts" \
  --early-dev "$jacobians/common_l333" \
  --late-dev "$jacobians/historical_a7_l525" \
  --late-source "$track/pilot_results/receipts/historical_l525_source" \
  --output /tmp/scientific-al-agent-pilot-reanalysis
```
