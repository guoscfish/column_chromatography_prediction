# Task D 科学提议协议 v1

B、C 使用同一份 [System Prompt](SCIENTIFIC_PROMPT.md) 和现有 A7 baseline 的全池分组表。R0 共用提议此后各自回合绑定当前 checkpoint、可见 L/U、分子映射、M2 和实发消息。包内 O 行保存已观测端点。C 行包含预测与公开实验条件。M2 只由本臂实际冻结的批次和揭示反馈推进。推理服务收到的科学提议看不到 IVR 排名。

答卷包含 32 个有序、唯一的候选 ID。每点交付边际学习目的以及适用的结构化引用和假设 ID。批次层交付策略、真实反馈解读和联合价值审查。R0 使用 `NO_PRIOR_BATCH`。后续反馈须以最新批次中至少一个可见 O-ID 为锚。假设更新可以为空。主机从候选状态映射分子、锚点和条件轴，复核科学引用、假设版本和证据可见性。科学动机与预期收益仍由模型给出。局部补丁仅修改诊断放行的位置，无法解析的首答走整批重答。每个科学状态允许一次补正，修补无效则保留该状态和失败记录。

科学提议与实际采集分别封存。B 的采集批与合规提议一致。C 接受融合规则产生的最终唯一 B32 后，才将真实所选行写入记忆。原始理由、引用与被拒候选留在提议和替换回执，已通过校验且基于可见证据的假设可以延续。

## Mac 网关

`gateway_dispatch.py` 复用正式 Astra/xhigh 的 Tremend Responses JSON 配置、物理 key lease、请求超时、服务端模型身份校验和响应归档。Mac journal 保存完整实发请求、唯一请求 SHA、预留额、原始供应商回复与回传记录。各次物理派发共用批准余额和 50 网关单位上界。完成的回执以无缓存估计扣留，另保存按缓存用量计算的估计。最终实际网关账额须逐笔核对。通信中断且无完整回执时，继续保留最坏预留，等待原请求对账。已归档结果只重投递原回执。

```sh
/Users/fish/miniforge3/envs/fish/bin/python -m research.llm_numerical_overnight_20261205.gateway_dispatch \
  --outbox "$TASK_D_OUTBOX" --journal "$TASK_D_MAC_JOURNAL" \
  --authorization "$TASK_D_API_AUTHORIZATION" --watch
```

`--status` 只汇总本地物理派发、预留和用量，不发请求。GPU 侧先生成隔离资格请求，资格证据验证通过后才发布正式 outbox。正式逻辑提议至多 25 个，资格阶段物理请求至多三次。标准派发路径仅接受既有 Tremend 私密 key pool。

上午单独获准的第四笔资格使用一次性、绑定精确请求 SHA 的授权。它沿用原 50 单位总账本，单笔预留为 2.444288 单位。冻结后，Mac 正式 outbox 与资格 outbox 分开，避免未派发的资格修补进入正式队列。

若同一已批准路由的结算日志表明原输入预留上限过低，可保持原授权身份、费率和总金额，仅提高新派发的输入预留。提交新授权文件和 `--amendment-evidence` 后使用 `--register-amendment` 单独登记，原始授权及派发记录继续保留。`--reconcile JOB_ID` 只用该 job 已封存的完整原始答卷和元数据，复核后写单独的恢复回执。资格允许最多一次在已核验的逻辑槽上验证 Responses SSE，选项为 `--key-slot key_01 --wire-mode responses_stream`。请求与模型身份仍由同一合同检查。

固定通过资格的逻辑槽和传输方式。Mac 派发和 EIT 科学校验均核对该绑定。流式响应创建与终止时，账本保存客户端请求 ID、网关或上游返回的请求 ID、响应模型、推理等级和可用用量。如果返回 `response.incomplete` 或 `response.failed`，保存服务端随事件提供的原因或错误码。完整答卷和已揭示数据按原协议封存。终态失败只重投原回执，避免重启触发重复派发。

对于正式运行中确认为原槽位 `key_01`、Astra/xhigh 已创建且流缺少终态的 C-157-R1，可以在原 Mac 派发器空闲退出后用 `--retry-formal-transport d-formal-C-157-r1` 启动一次有记录的传输重试。该重试使用同样的完整科学消息、独立的物理请求 ID 和原共用预算锁。失败回执继续保留。完整的同身份返回作为独立恢复回执与原请求绑定，并用相同科学协议校验。 [原断流对账](results/task_d/c157_round1_transport_failure.json)

夜间三笔资格的实发请求体为约 445–449 kB，均包含 2,997 条候选和 333 条观察。网关记账输入为 141,094–446,018 tokens。请求大小与计费记录的变化幅度需要按三层请求 ID 对账，然后决定是否修改输入编码、输出预算或路由。 [首笔对账](results/task_d/first_qualification_gateway_reconciliation.json) · [后两笔对账](results/task_d/qualification_2_3_gateway_reconciliation.json)

```sh
python -m pytest -q research/llm_numerical_overnight_20261205/test_llm_protocol.py
```
