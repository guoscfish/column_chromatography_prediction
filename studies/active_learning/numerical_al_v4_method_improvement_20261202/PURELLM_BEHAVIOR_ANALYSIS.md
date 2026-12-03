# PureLLM-A7/M2 行为复核

五个 seed 的历史 Astra/A7-M2 轨迹均有 L333–L1485 的 37 个预算点及 36 次接受选点，共 5,760 个选点和 185 份经核验的 checkpoint。归档位于本机 Git 对象库的 `1dbbdee0a732fad48156d957805c6b8a115bc575`，来源 GPFS 为 `/1/column_chromatography_prediction/purellm_a7`。40 项归档 SHA-256 全部通过。逐轮还核对了接受顺序、冻批哈希、训练前后 checkpoint 链、split、下一轮观察集合以及有序 L/U。训练分卷保存验证、训练历史和科学记忆，回复归档保存模型身份、修复和重试；选前数值复核只读取已封存预测及其角色 ID。 [正式归档](https://github.com/guoscfish/column_chromatography_prediction/tree/1dbbdee0a732fad48156d957805c6b8a115bc575/reports/purellm_a7_final_20261130) · [V4 复核回执](behavior/receipt.json) · [Checkpoint 台账](behavior/purellm_fit_provenance.csv)

轨迹采用 GPT-6.2 Astra xhigh 与 M2。外部干预审计核实至少 24 轮采用针对轮次的内容指导或本地修改，另有 887 R3 使用更新后的通用约束整批重答。真实首次回复核验和恢复后容器的首判应分别解读。正式批次文件记录的首判为 121 合法和 59 拒绝。全部 180 次新拟合的设备型号记录为 RTX 3090 99 次、A100-SXM4-80GB 76 次、A100 80GB PCIe 5 次，五个 L365 拟合均为 RTX 3090。真实 validation gain 保留在各自轨迹的原始合同下。 [外部干预与 Prompt 审计](../../../reports/PURELLM_A7_EXTERNAL_INTERVENTION_AUDIT_20261130.md) · [逐轮行为](behavior/round_behavior.csv)

## 同口径的七方法行为

从 V2 Stage A 补入 V3 五个继承方法在 L333、L365、L397 的封存选点，完整重建 7 × 5 × 36 个 B32。分子按 canonical SMILES 计。不同分子数统计本批内部，新分子数以当轮已标注 L 为参照。化学距离使用 V3 纵向诊断的 seed 固定 L333 尺度，对当前 U 计算到 L 的平均覆盖半径降幅。严格单因素对保持同分子、CAS、柱规格、纯度、密度和其他记录条件相同，缺失上下文不会计为严格对，批内对和批对 L 的计数分别保留。流速对单独报告，模型输入相同的实物条件对可用于讨论重复性。 [完整批次清单](behavior/accepted_batch_ids.csv) · [条件对](behavior/strict_condition_pairs.csv) · [行为图](behavior/selection_behavior.png)

L333 五 seed 共享冻结 checkpoint。PureLLM 首批平均 31.8 个不同分子、18.8 个新分子、17.55% 化学平均半径降幅。Fixed Chemical 分别为 29.0、21.4、18.41%，Gradient-IVR 为 29.2、8.0、10.90%，Random 为 30.2、5.2、7.03%。PureLLM 首批在共同 K3 QBC 上的平均分位为 83.28%，高于 Random 的 50.32% 与 Fixed Chemical 的 52.80%，低于 Gradient-IVR 的 91.63% 与 Core-set 的 88.46%。与 Gradient-IVR 的首批平均相交 2.6 个 ID。L365 以后同预算状态的训练支持和 checkpoint 已分叉，逐预算交集属于轨迹行为描述。 [五 seed 逐预算配对行为](behavior/purellm_paired_behavior.csv) · [逐轮行为](behavior/round_behavior.csv)

同一 L333 状态上的 V2 Gradient-IVR singleton 分位，PureLLM 平均为 81.26%，Random 51.76%，Fixed Chemical 55.42%，Gradient-IVR 96.04%。PureLLM 选前预测另提供 q10、q90 的绝对间距分位，180 轮均值 66.66%。候选池存在 q90 低于 q10 的行，按轮平均 0.99%，单轮最高 13.77%。绝对间距作为预测信号使用。后续状态没有同 checkpoint 的 QBC 委员会及 Gradient-IVR 工件时保留空值。 [逐轮信号](behavior/round_behavior.csv)

全部预算平均，PureLLM 每批 31.17 个不同分子，高于六种数值方法的 27.38–29.77。随候选池剩余新分子减少，七种方法全程平均新分子均为每批约 1.34–1.37 个。PureLLM 的平均化学半径降幅为 3.86%，而六种数值方法为 4.55%–8.91%。其 B32 对历史 L 平均形成 50.53 对严格 EA fraction 对照、17.08 对严格上样体积对照，批内分别为 0.20 与 0.19 对。PureLLM 早期分子探索、后期与历史条件锚的联系和较低批内分子冗余可以同时存在。仅以化学距离追踪批次会漏掉历史条件对。 [逐轮行为](behavior/round_behavior.csv) · [严格条件对](behavior/strict_condition_pairs.csv)

Latent coverage 在历史 checkpoint 自有表示空间中计算，使用到当前 L 的平方欧氏距离。沿用 V3 已封存的 1,000 个选点状态，L333 的 35 个状态用共享 capture。PureLLM 的其余 175 个状态及 V3 继承窗口的 50 个 L365/L397 状态使用已核验 checkpoint 进行 CPU 推理。学到的表示覆盖用于描述各自轨迹中的几何变化。 [PureLLM 全序列推理](behavior/purellm_latent_full.csv) · [V2 继承状态推理](behavior/numerical_latent_early.csv)

## PureLLM 自有状态上的离线反事实

在五个 seed 的 L333、L525、L813、L1005 使用实际 CUDA 训练 checkpoint，以 CPU 重提取 128D latent。核对了 checkpoint 文件 SHA-256、tensor state、训练与候选顺序。每个冻结状态比较实际接受的 B32，以及同一 L/U 上两种 selector 各五种化学–latent 权重。Facility Location 使用固定 U0；Core-set 在当前 U 执行 farthest-first。表内几何统一用当轮 L 拟合的化学尺度以及该 checkpoint 的 latent。数值用于描述选择机制，同一状态没有执行候选方法的 QGeoGNN 重训。 [逐状态反事实](behavior/purellm_frozen_replay.csv) · [推理回执](behavior/purellm_frozen_replay.receipt.json)

在 15 个 PureLLM 后续状态上，实际接受批次每轮平均有 51.93 对批对历史 L 的严格 EA 对照、14.47 对上样体积对照。预设 `alpha=0.75` 的 Fusion Core-set 分别为 23.73 与 0，Fusion Facility Location 分别为 23.60 与 0。两种融合在当前 U 的化学平均半径降幅分别为 6.0% 和 13.3%，纯 latent 端点约为 4.1% 和 6.3%。对应 latent 降幅分别为 16.4% 和 16.3%，纯 latent 端点约为 18.6% 和 23.3%。该取舍支持把化学补充信号带入受控同 selector 重训。严格条件对是独立于距离覆盖的另一项可复核行为，尚无证据要求把它直接加入 V4 选点目标。 [逐状态反事实](behavior/purellm_frozen_replay.csv)

Phase D 已交付五个真实首批的有序 canonical ID。L333 起点共享与 L365 历史训练设备分别记录，是否可复用 L365 性能由 V4 的同设备资格与重放收据决定。 [首批重放输入](PURELLM_PHASE_D_BATCHES.json)

## 复现

从已存在的研究分支对象提取归档，并使用能运行项目 SciPy、RDKit、PyTorch 的环境。从项目根目录运行以下命令。L333 采集信号可选读入经核验的历史 K3 capture 和 V2 A100 singleton scores，缺失时 CSV 保留空值。

~~~sh
mkdir -p "$V4_ARCHIVE_TMP" "$V4_OUTPUT/behavior"
git archive 1dbbdee0a732fad48156d957805c6b8a115bc575 reports/purellm_a7_final_20261130 |
  tar -x -C "$V4_ARCHIVE_TMP"
archive="$V4_ARCHIVE_TMP/reports/purellm_a7_final_20261130"
study=studies.active_learning.numerical_al_v4_method_improvement_20261202
python -m "$study.history" \
  --purellm-archive "$archive" \
  --output "$V4_OUTPUT/behavior" \
  --l333-capture "$V4_L333_CAPTURE" \
  --gradient-stage-a "$V4_STAGE_A_SCORES" \
  --phase-d-batches "$V4_OUTPUT/PURELLM_PHASE_D_BATCHES.json"
python -m "$study.purellm_replay" \
  --purellm-archive "$archive" \
  --behavior "$V4_OUTPUT/behavior" \
  --scratch "$V4_ARCHIVE_TMP/replay-scratch" \
  --output "$V4_OUTPUT/behavior/purellm_frozen_replay.csv"
python -m "$study.purellm_replay" \
  --purellm-archive "$archive" \
  --behavior "$V4_OUTPUT/behavior" \
  --scratch "$V4_ARCHIVE_TMP/replay-scratch" \
  --output "$V4_OUTPUT/behavior/purellm_latent_full.csv" \
  --skip-counterfactual --budgets $(seq 333 32 1453)
python -m "$study.purellm_replay" \
  --early-numerical-checkpoints "$V4_STAGE_A_EARLY" \
  --behavior "$V4_OUTPUT/behavior" \
  --scratch "$V4_ARCHIVE_TMP/replay-scratch" \
  --output "$V4_OUTPUT/behavior/numerical_latent_early.csv"
python -m "$study.history" \
  --purellm-archive "$archive" \
  --output "$V4_OUTPUT/behavior" \
  --l333-capture "$V4_L333_CAPTURE" \
  --gradient-stage-a "$V4_STAGE_A_SCORES" \
  --purellm-latent "$V4_OUTPUT/behavior/purellm_latent_full.csv" \
  --numerical-latent "$V4_OUTPUT/behavior/numerical_latent_early.csv"
~~~

`V4_STAGE_A_EARLY` 为历史 V2 Stage A 导出根目录。所需文件是五个继承方法、五个 seed 的 `windows/<method>-<seed>/round_{01,02}/model/best.pt` 及对应 `acquisition_artifacts/contract.json`。
