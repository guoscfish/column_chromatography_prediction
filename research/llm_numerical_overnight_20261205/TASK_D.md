# Task D 三轮融合实验合同

Task D 检验科学提议经数值约束后能否同时改善 PureLLM 和强数值采集的真实预测学习效率。固定 4g Row-level、seed 157、887、2357、6101、12203，预算为 L333、L365、L397、L429。主比较为 C 对 A，C 对 B 用于检验数值约束对本次科学决策协议的作用。两项比较以相同 seed 的开发结果配对。

## 公共状态和决策协议

- A 使用正式 Current-U Gradient-IVR。B 执行科学提议中通过校验的有序 B32。C 先从本臂当前权重和有序 L/U 计算完整 IVR B32，再提交相同协议的科学提议并筛选替换。首轮 B/C 仅产生一份共同提议，后两轮从各自状态独立产生提议。送给 LLM 的数据包括本臂观测、候选特征和预测，以及准确的历史采集反馈。数值筛选产生的排名和风险量留在主机。
- 用旧 A7/M2 的科学要求约束新版精简回复。每个候选给出边际学习理由，结构化引用支持该点，联合复核检查互补与冗余。后续轮解释本臂最近实测反馈，有证据时更新假设。主机补齐分子映射和条件锚，核算严格物理差异、模型输入差异和单位。程序绑定 Prompt、映射、checkpoint、L/U、请求和回执。只有最终 B32 的标签进入本臂训练和下一轮 M2。 [科学 Prompt](SCIENTIFIC_PROMPT.md) · [协议实现](LLM_PROTOCOL.md)
- 所有新增拟合使用同物理 A100、原 QGeoGNN、固定 seed 初始化、损失、训练 RNG、早停、L333 尺度和 416 行开发集。按批顺序追加到 L，从 U 保序删除。冻结最终选点回执后只揭示这 32 行。封存测试标签读取预算为零。V4 旧卡 UUID 与本次 GPU0 不同，本次 A 从共同 L333 起点在目标卡计算。 [V4 训练与数值实现](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/README.md)

## C 臂替换规则

正式 IVR 使用当轮 U 均匀参考、`q50` 两端点等权、固定 L333 尺度、512 维 CountSketch、精度为 1 的先验和单位观测噪声。以原有序 B32 的完整风险减量 `G0` 为分母。替换后完整批次须保留至少 `0.95 × G0`。对数值边界保守裁决，并用可独立核对的两输出条件化公式对整批重新计算。5% 的定义仅作用于选前 IVR 代理风险。

按经过核验的严格物理条件对、其他结构化证据、新分子以及原提议顺序处理候选。未经核验且未带来可核实新分子覆盖的候选保留拒绝回执。每个候选枚举仍可移除的原 IVR 槽。科学理由需要的同批锚必须已经在拟执行批次并保持在批内。先选覆盖尾部合格的试算，再按完整风险减量最大值与当前 U 顺序决定移出位置。允许以严格物理条件对或新增分子覆盖为有据的尾部代价，并记录代价。新点沿用被移出点的槽位。已接受的替换和必要锚保持至终批。

每接受一次重新计算完整目标和覆盖。最多接受八个真正的批外点，达到名额后只记录后续提议。已在原 IVR 中的行单列重合。零可接受点时执行原 B32。请求或格式故障耗尽后的路径标记未完成。 [控制器](fusion.py) · [GPU 入口](task_d.py)

## 计算预算与评价

Task D 最多 45 次主拟合。三轮 A/C 在 L333 共享五个梯度状态，按该共享计算为最多 25 个不同 bank，夜间授权最多 30 个正式梯度 bank。参考 V4 的单 bank 290–325 秒、单拟合 45–90 秒，25 个 bank 与 45 次拟合约需 2.6–3.4 A100·小时，另计推理、替换试算、I/O 和等待。首轮 5 个共享提议，后两轮 20 个独立提议，正式接受方案最多 25 个。资格预算最多 3 个完整方案。API 合计上限 50 网关单位，覆盖资格、修复和失败。按同一已对账路由历史费率逐次保守预留，实际扣费以网关账单为准。

以逐 seed 的 combined NRMSE 及四点梯形积分除以 96 得到的 AULC 为主要读数。逐臂记录 V1/V2 RMSE、覆盖、严格条件响应差值误差、批次重合、C 臂实际替换数和每次完整批次风险减量。计算成本拆为梯度、选点、重算、训练和 API。对 PE/EA 与样量报告有效条件对数量及 V1/V2 差值 MAE。缺轮的完整窗 AULC 留空，不插值。对路径增益按三条真实学习曲线判读，条件响应和风险代理用于解释。三轮后结束本次运行。 [评估入口](summarize_task_d.py)

## 运行与恢复

EIT 输出为 `/1/column_chromatography_prediction/llm_numerical_overnight_20261205/task_d`。GPU 协调器通过 `run_task_d_eit.sh` 使用 GPU0 共用物理锁。Mac 的 `bridge_task_d.py mac` 仅通过已校验 SSH 同步研究请求和回复，`gateway_dispatch.py` 负责私密本地预算账本。运行资格通过后，将 `qualify_task_d.py` 输出的 `qualification_release.json` 放到 EIT 输出根。恢复沿用相同部署、资格和账本。`round_*_complete` 为协调节点标记，分析以各轮的拟合及批次回执为准。

夜间三个资格调用后暂停。12 月 6 日上午经用户授权追加的一笔 seed 6101 资格在固定的 `key_01` 和 Responses SSE 上返回完整 Astra/xhigh 答卷。同一原答卷通过离线科学审查，未发修复请求。`operator_status.json` 保留夜间暂停原因。GPU0 上的五个共同 L333 bank 与原 IVR B32 按原 checkpoint、L/U 和物理卡核对后沿用。 [追加资格回执](results/task_d/followup_qualification_6101.json)

```bash
python -m research.llm_numerical_overnight_20261205.qualify_task_d \
  --runtime /private/tmp/llm-numerical-overnight-20261205 --seed 6101
```

有合格资格回执后，在 EIT 完成已绑定部署的程序恢复，并从 Mac 启动回执同步。`DEADLINE_UNIX` 采用当次可用实例的计算截止时间，Mac 侧沿用私密账本。第二轮恢复核验发现，M2 假设字典在不同进程中的键顺序会改变 JSON 消息字节。恢复入口对照已封存请求的内容摘要与状态绑定，再把原始消息字节交给原科学运行器。消息值、假设状态、选择规则和已付费请求均按原记录使用。 [恢复入口](resume_task_d.py)

第二轮五份首答均引用了最新可见 O，也提到当前 C 候选来解释下一步决策。恢复入口分别核对两类 ID，要求实际反馈至少包括一个最新 O，并逐项确认 C 仍在本臂候选池内。第二轮首答若同时有其他错误，保持已有的精确修复作用域，并复用已付费修复。四份修复返回的是按原授权槽排序的稀疏假设数组，第三轮 C-6101 也触发同一结构错误。恢复入口按原 `repair_id`、假设 ID 和预期版本补齐表结构，以冻结首答中的原文填入锁定槽，再走原科学校验。第三轮沿用相同的 O/C 引用核验。所有原始回复、候选顺序和冻结 Prompt 均保留。触发兼容时在接受回执记录操作。 [回归测试](test_llm_protocol.py)

```bash
bash "$TASK_D_DEPLOY/research/llm_numerical_overnight_20261205/run_task_d_eit.sh" \
  /1/column_chromatography_prediction "$TASK_D_DEPLOY" "$DEADLINE_UNIX" resume_task_d
python -m research.llm_numerical_overnight_20261205.bridge_task_d mac \
  --runtime /private/tmp/llm-numerical-overnight-20261205 --deadline-unix "$DEADLINE_UNIX" \
  --ssh-port "$EIT_SSH_PORT"
```

某个 seed 的第二轮有断点时，可从已完成三臂 L397 的 seed 继续第三轮。`--r2-subset` 核实拟合、标签揭示和科学历史的回执，并将原合同摘要和子集回执写入 `r2_subsets/<seed 列表>/manifest.json`。子集完成后，全局状态仍为 `PARTIAL`，子集状态为 `SUBSET_COMPLETE`。本次 EIT 部署把支持子集的脚本保存为 `run_task_d_eit_subset.sh`。补齐剩余 seed 后，使用普通恢复入口完成全局封存。

C-157 第二轮的授权传输重发绑定原请求、原断流回执和一次独立物理调用。验收端从独立的 `reconciled_provider_reply.json` 读取恢复件，原回执保留。重发完整返回后，仍须通过冻结的科学校验。当这份答卷需要合同原定的一次科学修复时，网关校验恢复件与唯一重发终态和旧失败回执的摘要，才允许沿原路由为该修复预留预算。其余请求沿用原有检查与总额。 [网关入口](gateway_dispatch.py)

第三轮 C-157 的定向科学修复触发通用预算闸门。原断流单的网关请求 ID 与本地 HTTP 回执逐字匹配，已核实实扣为 0.807034 网关单位。通过离线账务侧车结算该笔，保留原 2.444288 预留和独立重发回执作为审计证据。释放的差额只可为固定 SHA 的 C-157 第三轮修复预留，仍受 50 网关单位总上限和单次修复规则约束。 [原断流对账](results/task_d/c157_round1_transport_failure.json)

```bash
bash "$TASK_D_DEPLOY/research/llm_numerical_overnight_20261205/run_task_d_eit_subset.sh" \
  /1/column_chromatography_prediction "$TASK_D_DEPLOY" "$DEADLINE_UNIX" \
  resume_task_d --r2-subset 887,2357,6101,12203
```
