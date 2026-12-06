# 柱色谱 LLM 与 Numerical 夜间实验报告

12 月 6 日续跑后，Task B 已完成 L813，Task C 已完成 L365。Task D 的五个 seed、三个实验臂于 16:10 全部完成 L333–429，正式拟合 **45/45**。融合的完整短窗 AULC 略优于 IVR，L429 平均误差高于 IVR，PureLLM 的全窗 AULC 和终点均值最好。详见[五 seed 最终结果](#task-d-五-seed-最终结果)。

## 夜间实例封存状态

2026 年 12 月 6 日，上海时间。夜间 EIT 42086 实例在前一日 23:56:02 启动，设置时长 10 小时，计划截至 09:56:02。Task D 和 Task C 使用 GPU0，Task B 使用独占的 GPU1。夜间共封存 **173/240 次主拟合**，使用 **84/120 个梯度 bank**，其中包含 Task D 的五个起点预检。桥接拟合和封存测试标签读取均为零。 [EIT 实例详情](https://hpc.eitech.edu.cn/console/task-debug/detail/a22101850964357120146390)

| 任务 | 当前证据 | 实验分母 |
| --- | --- | --- |
| D 多轮融合 | 暂停。三次资格没有取得可校验的 Astra/xhigh 完整答卷，五个共同起点的数值预检已封存 | 0/45 正式拟合，0/25 正式提议，0/3 资格通过，5 个预检 bank |
| C 单点替换 | 五 seed 的三臂同卡重训全部完成，局部机制结果通过原合同门槛 | 15/15 正式拟合，0 API，0 新梯度 bank |
| B 分阶段切换 | 暂停于租约前。20 条轨迹全部封存至 L749，L781 封存 18/20 | 158/180 次主拟合及 79/90 个梯度 bank，零桥接和 API |
| A 旧 Prompt 消融 | 保留既有审计与协议结果，当前排程为暂停 | 新增拟合和 API 为零 |

## Task D 多轮融合

夜间实例封存时，C 对 A 和 C 对 B 的正式拟合尚未开始。Task C 的结果支持开展多轮比较。三个预算节点和三臂的比较口径已固定，完整窗 AULC 使用 L333、L365、L397、L429 的四点积分。 [Task D 合同与恢复](TASK_D.md) · [科学协议](LLM_PROTOCOL.md)

五 seed 的共同 L333 在目标 GPU 复算完成。五个 Current-U 梯度 bank 合计耗时 1562.9 秒，完整 IVR 批次选择合计 8.7 秒。预检矩阵只有各臂共享的 L333 起点。 [开发起点指标](results/task_d/preflight/nrmse_matrix.csv) · [EIT 数值成本](results/task_d/preflight/cost_by_arm_and_shared_requests.csv)

三笔资格请求的网关计费合计约 **3.0509 网关单位**，本地运行账本保守占用 6.052864 单位。首笔上游耗时 294 秒，Mac 等待 900 秒后超时，未取得正文。第二笔网关面板标记 `xhigh`，Mac 原始答卷明确返回 `medium`，推理 token 为零。第三笔固定首笔的官方直连路由，Responses 流收到 HTTP 200 后以 `response.incomplete` 结束，后台未显示进一步终止原因。Mac 私密回执保留在 `/private/tmp/llm-numerical-overnight-20261205/gateway_journal`。 [首笔对账](results/task_d/first_qualification_gateway_reconciliation.json) · [后两笔对账](results/task_d/qualification_2_3_gateway_reconciliation.json)

## Task C 单点替换

相对原 IVR，历史 LLM 提议的一点替换使 L365 开发 combined NRMSE 从均值 **0.691792** 降到 **0.680648**，下降 **1.61%**，五个 seed 均改善。确定性匹配替换的均值为 **0.683913**，LLM 替换进一步降低 **0.003265**，四个 seed 改善。seed 157 上确定性替换更好。seed 12203 两个替代点共享严格对照锚，但 latent 尾部收益有差异，正式代理风险代价相差约 0.02625 个百分点。 [正式汇总](results/task_c/task_c_summary.json) · [逐 seed 曲线](results/task_c/task_c_curves.csv)

| seed | A 原 IVR | B LLM 替换 | C 匹配替换 |
| ---: | ---: | ---: | ---: |
| 157 | 0.718885 | 0.713598 | 0.699922 |
| 887 | 0.522391 | 0.509796 | 0.511177 |
| 2357 | 0.573415 | 0.560958 | 0.578647 |
| 6101 | 1.031036 | 1.011461 | 1.018134 |
| 12203 | 0.613233 | 0.607429 | 0.611686 |

相对原 IVR，B 的开发集严格 EA 响应差值 MAE 在 V1、V2 分别下降 5.68%、4.14%。样量响应变化小于 0.02%，两个主轴均通过原 5% 护栏。完整批次风险约束和覆盖尾部门槛按归档的正式 CUDA bank 复核通过。三臂训练合计 489 秒。 [条件响应](results/task_c/task_c_condition_response.csv) · [机制图](results/task_c/task_c_mechanism.png) · [复现与回执](TASK_C.md)

## Task B 分阶段切换

原历史 L525 的五份权重及数值自有起点的五份权重均已在 GPU1 通过资格。历史权重回放 combined NRMSE 最大绝对差约 `5.66e-8`。数值起点五个 seed 的差为零。五个自有 IVR L525 起点在目标卡重算后的 B32 也全部逐位匹配归档顺序。 [Task B 入口与恢复](TASK_B_RUN.md) · [五 seed 数值资格](results/task_b/cohort_L589/numerical_L525_reselection.csv)

共同 L621 的切换 IVR、同卡历史继续、切换 Random 和自有 IVR 的五 seed 终点 NRMSE 均值依次为 **0.411369、0.425008、0.444883、0.429311**。局部 AULC 相对同卡历史继续降低 0.007389，3/5 seed 改善。相对切换 Random 降低 0.012646，4/5 seed 改善。包含各自早期前缀的 L333–621 完整路径 AULC 相对自有 IVR 降低 0.005693，4/5 seed 改善。 [三轮逐 seed 配对](results/task_b/L621/paired_aulc.csv) · [五 seed 曲线](results/task_b/L621/learning_curves.png)

最后完整配对点 L749 的结果如下。AULC 改善为对照减切换 IVR，正值表示切换后曲线误差更低。 [L749 逐 seed 曲线](results/task_b/L749/learning_curves.png) · [逐 seed 配对数据](results/task_b/L749/paired_aulc.csv) · [机制图](results/task_b/L749/mechanisms.png)

| 路径 | L749 平均 NRMSE | 切换 IVR 的配对 AULC 改善 | 改善 seed |
| --- | ---: | ---: | ---: |
| 历史 PureLLM → IVR | **0.359357** | — | — |
| 同卡历史批次继续 | 0.372442 | 0.013959，L525–749 | 4/5 |
| 历史 PureLLM → Random | 0.432216 | 0.041501，L525–749 | 5/5 |
| 自有 Current-U IVR | 0.369220 | 0.009339，L333–749 | 4/5 |

相对同卡历史继续，L749 最差 seed 12203 的终点 NRMSE 恶化 1.88%，在 3% 护栏之内。严格 PE/EA 的 V1 和 V2 差值 MAE 从 1.95379、3.40336 mL 降到 1.78829、3.09557 mL。样量两端点误差变化在 5% 内。L749 同时通过本节点的局部 AULC、终点与条件响应护栏。原合同的 L813 终点尚未检验。 [严格条件响应](results/task_b/L749/condition_response.csv)

| Task B 路径 | 实际主拟合 | 实际新 bank | 训练及开发验证秒数 | 梯度 bank 秒数 |
| --- | ---: | ---: | ---: | ---: |
| 同卡历史批次继续 | 40 | 0 | 2475.1 | 0 |
| 自有 Current-U IVR | 40 | 40 | 1982.5 | 12426.9 |
| 历史 PureLLM → IVR | 39 | 39 | 2038.7 | 12127.5 |
| 历史 PureLLM → Random | 39 | 0 | 1984.3 | 0 |

09:33:52 暂停时，L781 已封存 18/20 条轨迹。Seed 12203 的切换 IVR 和切换 Random 尚待拟合。协调器为下一数值步骤保留 480 秒的安全余量，在 09:40 的封存截止前停于已验证断点。 [最后封存状态](results/task_b/latest_20261206T093354/status_snapshot.json) · [逐臂计算台账](results/task_b/last_sealed_compute.csv) · [恢复入口](TASK_B_RUN.md)

## 夜间封存时的续跑计划

优先恢复能完整回传并核验的 Astra/xhigh 路由，再运行固定三轮 Task D。用 C−A 判断科学提议是否给强 IVR 增添收益，用 C−B 判断数值约束是否改善 PureLLM。Task C 提供了受约束单点替换的局部证据。Task B 在 L749 呈现可复查的阶段性收益，完成原定 L813 后再做正式推进判断。

## 12 月 6 日上午续跑

EIT 42098 保留原两块物理 GPU 和 GPFS，页面计划截止为 20:02:27。Task B 于 **11:28:35** 到达共同 L813，五 seed 四臂全部封存，累计 **180/180 次拟合、90/90 个梯度 bank**，桥接和 API 为零。L781 的切换 IVR 局部 AULC 对历史继续改善 0.013986（4/5），对 Random 改善 0.045635（5/5）。样品量 V1 严格响应差值 MAE 在该节点恶化 7.49%。 [L781 配对判定](results/task_b/L781/decision.json) · [L813 终态](results/task_b/L813_execution_receipt.json) · [新实例详情](https://hpc.eitech.edu.cn/console/task-debug/detail/a22106620187766784566161)

共同 L813 的切换 IVR、同卡历史继续、切换 Random 和自有 IVR 平均终点 NRMSE 依次为 **0.352769、0.371562、0.441820、0.360750**。切换 IVR 的局部 AULC 相对历史继续改善 0.014324（4/5），相对 Random 改善 0.049750（5/5）。含早期前缀的 L333–813 AULC 相对自有 IVR 改善 0.008186（4/5）。相对历史继续，平均终点改善 4.52%，但 seed 2357 恶化 4.57%，超过 3% 护栏，**Task B 未通过原合同的全部推进门槛**。严格 PE/EA 的两端点差值 MAE 分别降低 12.79%、15.80%，样品量两端点分别增加 2.27%、0.19%，均在终点护栏内。 [L813 正式判定](results/task_b/L813/decision.json) · [逐 seed 数据](results/task_b/L813/paired_aulc.csv) · [学习曲线](results/task_b/L813/learning_curves.png) · [机制图](results/task_b/L813/mechanisms.png) · [计算台账](results/task_b/synchronized_compute.csv)

经单次追加授权，Task D 的 seed 6101 资格在固定逻辑槽和 SSE 上用 404.7 秒完整回传。原始响应确认 Astra/xhigh，32 个候选与结构化引用通过校验。主机原先把 2,001 字符的联合审查误判为缺失。移除该字符上限后，保存全段原文并离线重验同一答卷。该笔本地计费估算为 1.1583136 网关单位。任务已按原 L429 和 50 单位总额发布正式运行。 [追加资格回执](results/task_d/followup_qualification_6101.json)

正式首轮已封存五 seed 三臂的 15 次 L365 拟合。IVR、PureLLM、融合臂的平均 NRMSE 分别为 **0.691792、0.629281、0.668484**。融合相对 IVR 降低 0.023308，4/5 seed 改善。相对 PureLLM 平均恶化 0.039203，2/5 seed 改善。五个融合批共接受 37/160 个实际批外替换，各批完整 IVR 风险减量损失为 1.31%–4.66%。五份共有科学提议经六次物理请求封存，包含一次修复，首轮 API 估算合计 6.0382816 网关单位。 [逐 seed 曲线](results/task_d/formal_L365_20261206/nrmse_matrix.csv) · [融合机制图](results/task_d/formal_L365_20261206/fusion_mechanism.png) · [首轮 API 台账](results/task_d/formal_L365_20261206/r0_api_cost.json)

第二轮融合臂 seed 157 的请求以实际 `xhigh` 开始，响应流在完整终态前断开。网关记录 178 个输出 token、计费 0.807034 单位，详情未提供正文。其余请求继续处理；该状态只允许一次绑定原科学消息的传输恢复，保留独立收费回执。 [断流对账](results/task_d/c157_round1_transport_failure.json)

第二轮 GPU 进程重建请求时，M2 假设字典的键顺序随 Python 进程变化。抽查两 seed 的 B/C 共四份已发送请求，只有消息字符串摘要不同，解析后的完整内容和其他绑定完全一致。恢复入口逐项核对封存摘要并重用原字节，允许已有答卷继续按冻结规则验收，无新增推理。 [恢复入口](resume_task_d.py)

第二轮有八个科学修复请求已计入原账本。原校验将反馈文字中的合法待测 C 引用误作观测 O，修补器还误拒了只返回授权假设槽的稀疏列表。修正两处解析规则后，使用已付费答卷和修复对五 seed 的九份完整返回逐一重放，九份均通过。恢复沿用原候选和顺序，锁定假设条目仍完全由已封存原答提供。C-157 的流中断仍缺答卷。 [恢复规则与回归](TASK_D.md#运行与恢复)

四个配对 seed（887、2357、6101、12203）的三臂在 12:46 前均封存到 L397。IVR、PureLLM、融合的平均 NRMSE 分别为 **0.588957、0.576659、0.584496**。融合相对 IVR 的终点 NRMSE 降低 0.004461（2/4），L333–397 AULC 降低 0.016170（3/4）。相对 PureLLM，终点 NRMSE 增加 0.007838，AULC 增加 0.025668（各 1/4 改善）。这四个 seed 共接受 61/256 个批外替换，完整批次代理风险减量损失最高 4.769%。原五 seed 合同保留，第三轮对已封存的四个 seed 独立推进。 [配对指标](results/task_d/formal_partial_L397_20261206/paired_L397_summary.json) · [API 台账](results/task_d/formal_partial_L397_20261206/api_through_L397.json)

第三轮的 8 笔首发与 3 笔合同允许的定向修复均收到合格路由上的完整答卷。C-6101 的补丁只返回两个授权假设槽，且声明和版本号逐项等于其冻结科学历史。兼容入口按原 `repair_id`、槽位与假设版本约束补齐锁定条目，并离线重走严格校验，8 份正式提议均于 13:55 前后验收。全实验 API 账本覆盖 39 笔物理请求，确认成功项的本地费用估算为 **34.7727712 网关单位**。含资格、修复与已停止调用的保守预算占用为 **44.0345440/50**。该预算口径含失败请求预留。 [兼容规则](TASK_D.md#运行与恢复)

## Task D 四 seed 完整短窗

seed 887、2357、6101、12203 的三臂于 14:03 前封存到 L429。该快照显示五 seed 总计完成 **39/45 次拟合，22/25 份正式科学提议，22 个新梯度 bank**，封存测试标签访问为零。seed 157 已有三臂共同的 L365 结果。第二轮 C-157 的原流已计费 **0.807034** 网关单位且缺完整正文，当时暂停等待恢复授权。全局快照为 `PARTIAL`，四 seed 子集为 `SUBSET_COMPLETE`。 [封存状态](results/task_d/formal_partial_L429_20261206/status_snapshot.json) · [原合同与子集绑定](results/task_d/formal_partial_L429_20261206/subset_manifest_887_2357_6101_12203.json) · [C-157 断流证据](results/task_d/c157_round1_transport_failure.json)

| seed | A · IVR L429 | B · PureLLM L429 | C · 融合 L429 | C−A AULC | C−B AULC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 887 | 0.441286 | 0.493949 | 0.508828 | +0.013776 | +0.007807 |
| 2357 | 0.517738 | 0.450606 | 0.462585 | −0.002872 | +0.030810 |
| 6101 | 0.680517 | 0.594049 | 0.691467 | −0.031863 | +0.084213 |
| 12203 | 0.563482 | 0.537548 | 0.552369 | −0.023097 | −0.025973 |
| **均值** | **0.550756** | **0.519038** | **0.553812** | **−0.011014** | **+0.024214** |

融合相对 IVR 的全窗 AULC 在 3/4 seed 下降，终点 NRMSE 平均增加 0.003057，2/4 seed 改善。相对 PureLLM，AULC 平均增加 0.024214，终点 NRMSE 增加 0.034775，四个 seed 的终点均较高。当前四 seed 给出融合相对 IVR 的早期学习收益迹象，尚无同时优于两条基线的证据。 [学习曲线](results/task_d/formal_partial_L429_20261206/learning_curves.png) · [逐 seed 逐轮 NRMSE](results/task_d/formal_partial_L429_20261206/nrmse_matrix.csv) · [完整配对和机制数据](results/task_d/formal_partial_L429_20261206/paired_L429_summary.json)

四 seed 的 12 个融合批接受 **88/384（22.92%）** 个实际批外替换，末轮为 27/128。每批的完整 IVR 代理风险减量损失均在 5% 内，最大值 4.9823%。平均每批接受 7.33 个，观察到的结果无法仅归因于替换过少。L429 的融合严格 PE/EA 差值 MAE 为 **2.3814 / 4.5581 mL（V1/V2）**，IVR 为 2.4051 / 4.8425，PureLLM 为 2.6064 / 4.8404。四 seed 的上样量差值 MAE 接近。末批的 A/B/C 化学覆盖平均改善 7.65% / 8.94% / 8.28%，平均新增分子为 5.75 / 7.25 / 5.00。代理风险合规、覆盖和局部条件响应有独立的实测对应，判断总体学习收益仍以配对预测误差为准。 [机制图](results/task_d/formal_partial_L429_20261206/fusion_mechanism.png) · [候选及接受、拒绝原因](results/task_d/formal_partial_L429_20261206/scientific_candidates.csv) · [覆盖变化](results/task_d/formal_partial_L429_20261206/batch_coverage.csv) · [条件响应](results/task_d/formal_partial_L429_20261206/paired_condition_response.csv)

四 seed 完整窗的 A/B/C 训练耗时为 425.5 / 445.6 / 453.0 秒。A 和 C 分别新增 8、12 个梯度 bank，计算约 2477.3 和 3725.9 秒。共同起点的四个 bank 在 C 侧记一次，B 的梯度 bank 为零。C 的整批替换试算合计 18.5 秒。正式 API 为 35 笔物理调用，34 笔完整传回，完成项估算 33.6144576 网关单位。四个配对 seed 的最后一笔技术恢复复用已付费 C-6101 的答卷。 [数值成本](results/task_d/formal_partial_L429_20261206/cost_by_arm_and_shared_requests.csv) · [API 成本与预算口径](results/task_d/formal_partial_L429_20261206/api_through_L429.json) · [C-6101 离线重放](results/task_d/formal_partial_L429_20261206/c6101_compatible_replay.json)

该四 seed 节点用于保留原暂停时的分析。后续的正式结论以五 seed 配对为准。 [Task C 正式汇总](results/task_c/task_c_summary.json) · [Task B 终点判定](results/task_b/L813/decision.json)

## Seed 157 续跑

12 月 6 日 15:00，经授权采用与原请求完全相同的输入做一次传输重发。约 15 分钟后获得完整 Astra/xhigh 回执，费用估算为 1.245504 网关单位。所有选点合法，但 32 个候选均把自己的预测列作对照证据，另有理由与引用未绑定。按冻结协议针对这份完整答卷执行一次科学修复，费用估算 0.9998048。修复通过全部 32 个候选的离线校验，原失败、重发和修复分别留档。重发与修复均计入原 50 单位总额。

等待 API 期间，A-157 在原 A100 上独立完成 L397 和 L429，开发集 NRMSE 分别为 0.646358 与 0.574032。恢复后的原五 seed 协调器复用这两次拟合及其他四 seed 状态。B/C-157 第二轮和第三轮均已完成。 [A-157 独立回执](results/task_d/a157_independent_20261206.json) · [恢复规则](TASK_D.md#运行与恢复)

第三轮 C-157 的完整首答只有一个冻结假设命题与注册版本不一致。最后一次科学修复的许可槽位、假设 ID、版本和声明均通过校验。网关账本按已核实的 0.807034 单位结算原断流单，并保留原 2.444288 预留回执。释放的额度仅供这一笔修复，原 50 单位上限保持不变。全运行共 44 笔物理请求，其中 40 笔正式、4 笔资格。完成项费用估算 39.8472064 网关单位，含已核验实扣及未结算失败预留的账本合计 **47.4717252/50**。 [最终 API 台账](results/task_d/formal_L429_20261206/api_through_L429.json)

## Task D 五 seed 最终结果

五个 seed 已封存 60 个开发评价预算点、45 次正式增量拟合和 45 个 B32 批次。试验中接受 25 份正式科学提议，首次为五个共同状态各一份，后两轮由 B/C 各自状态独立产生。封存测试标签访问为零。 [最终状态](results/task_d/formal_L429_20261206/status_snapshot.json) · [完整曲线](results/task_d/formal_L429_20261206/learning_curves.png)

| seed | A · IVR L429 NRMSE | B · PureLLM L429 NRMSE | C · 融合 L429 NRMSE |
| ---: | ---: | ---: | ---: |
| 157 | 0.574032 | 0.666395 | 0.601037 |
| 887 | 0.441286 | 0.493949 | 0.508828 |
| 2357 | 0.517738 | 0.450606 | 0.462585 |
| 6101 | 0.680517 | 0.594049 | 0.691467 |
| 12203 | 0.563482 | 0.537548 | 0.552369 |
| **均值** | **0.555411** | **0.548509** | **0.563257** |

融合相对 IVR 的全窗 AULC 降低 **0.006215**，3/5 seed 改善。L429 终点平均误差增加 **0.007846**，2/5 seed 改善。融合相对 PureLLM 的全窗 AULC 增加 **0.017313**，2/5 seed 改善，终点平均误差增加 **0.014748**，1/5 seed 改善。PureLLM 的五 seed 全窗 AULC 和终点 NRMSE 均值最低。本轮支持融合相对 IVR 的小幅早期学习收益，完整五 seed 尚无同时优于两条基线的证据。 [逐 seed 及逐轮 NRMSE](results/task_d/formal_L429_20261206/nrmse_matrix.csv) · [配对差值](results/task_d/formal_L429_20261206/paired_differences.csv)

融合的 15 个 B32 共接受 **112/480（23.33%）** 个批外替换，平均每批 7.47 个，完整批次 IVR 代理风险减量损失最高 **4.982329%**。接受数量接近上限，单凭替换偏少无法解释预测表现。Task C 的匹配替换已提供单点科学候选的局部支持。若继续验证多点机制，优先在现有短窗增加匹配替换对照，检查科学排序在相同替换数量及数值代价下的作用。 [融合机制图](results/task_d/formal_L429_20261206/fusion_mechanism.png) · [科学候选审计](results/task_d/formal_L429_20261206/scientific_candidates.csv) · [覆盖变化](results/task_d/formal_L429_20261206/batch_coverage.csv) · [条件响应](results/task_d/formal_L429_20261206/paired_condition_response.csv)

L429 严格 PE/EA 差值 MAE 的 V1/V2 为 IVR **2.4632/4.8259 mL**、PureLLM **2.6777/5.1531 mL**、融合 **2.4151/4.7333 mL**，每 seed 有 101–118 个有效严格条件对。上样量差值误差在三臂接近。末批 A/B/C 的化学覆盖平均改善 7.534%/7.966%/7.953%，潜空间覆盖平均改善 13.737%/10.238%/13.812%。融合末批平均新增分子 4.6 个，IVR 和 PureLLM 分别为 5.2、7.2。 [覆盖、条件对和误差汇总](results/task_d/formal_L429_20261206/paired_L429_summary.json)

A/B/C 的主训练耗时分别为 580.22/610.05/562.61 秒。共计算 25 个新梯度 bank，A/B/C 分别计 10/0/15 个，耗时 3102.17/0/4664.74 秒。五个共同起点 bank 在 C 侧记一次。C 的完整替换目标试算耗时 23.11 秒。 [逐臂计算成本](results/task_d/formal_L429_20261206/cost_by_arm_and_shared_requests.csv) · [C-157 恢复证据](results/task_d/formal_L429_20261206/c157_transport_replay.json)
