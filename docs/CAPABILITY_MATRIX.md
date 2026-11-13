# 当前科学能力矩阵

2026-11-13最终复核（20261112任务）；**FULL_READY=false**。M=`b1a6ed7a7bdca05487eb13ddd7b62c8a70870b28`，原源码/入口/版本/配置与blob见 [来源矩阵](LEGACY_TO_NEW_CAPABILITY_MATRIX.md)，准确输入hash、首偏差/修复、实际训练结果见 [等价报告](EQUIVALENCE_REPORT.md)。实现、冻结模型、真实训练、选择和端到端资格分别列出，不按profile名字推断结果。

当前入口均为`python -m scripts.run_al`的schema3 config；真实Row统一用row.py/row_fit.py/RowBackend；数值用NumericalSelector→numerical_profiles→原acquisition核，LLM用RowAgentPacketBuilder→AgentSelector→录制或有界provider。无第二套正式工作流。

| Profile / 原版本来源 | 数据与冻结模型 | 实际TRAINING_EQUIVALENCE | SELECTION_EQUIVALENCE / Prompt | END_TO_END / 恢复 / 指标 |
| --- | --- | --- | --- | --- |
| free32_cwaware / M Nov1 CW-visible rerun | 五seed原L333输入/全U六输出PASS | 五seedL333/L365 PASS；L365采用原Free-CW32 | 10/10 r0/r1完整全池Prompt/消息/反馈/纠错/ordered32 PASS；不是CW16+LLM16 | 完整Free轨迹NOT_VERIFIED；共享事务/恢复已实现，不冒充本profile全预算NRMSE/AULC |
| free32_nocw / M five-seed historical-control-v1 | 五seed原L333 PASS；独立原NoCW catalog/role身份 | 共享五seedL333 PASS；NoCW取得批次后的L365未重训 | 10/10 r0/r1 PASS；独立Prompt，字段/历史/纠错无CW，非paired_v1 | 完整NoCW轨迹NOT_VERIFIED；后期hash-hint/unbounded完整对话未覆盖 |
| cw16_llm16_screen_v1 / M screened128 | 原128 shortlist与pending16/fallback冻结身份 | 共享L333 PASS；本profile后续fit未测 | 6/6：157/6101各r0/r1/r2，ordered32 PASS；原outgoing transcript UNKNOWN | 完整fit/reveal/metric轨迹NOT_VERIFIED；不能用重建消息授予LEGACY_EXACT |
| cw16_llm16_scientist_v2 / M astra_high_full_pool_20261001 | 新训模型生成的157 r0/r1/r2完整packet精确，L397全U2933×6 native0差 | 157 L333/L365/L397 PASS；其余共享L333 PASS | 常设4/4（157/6101 r0/r1），另157r2补充1/1；全剩余池补16、原完整请求/纠错/32ID PASS | **PASS：157两次历史离线转换**，全部32先freeze、历史labels、三fit、新权重validation/AULC严格0差、resume0动作；r2补充不算新AL轮次 |
| random32 / M fixed-U0-permutation-b32 | 五seed共享L333 PASS；原U0身份 | 共享L333 PASS；Random后续状态未重训 | 固定原U0一次permutation/原seed/每轮32切片独立参考PASS | 完整真实Random轨迹NOT_VERIFIED |
| gradient_lcmd32 / M q50-countsketch512-current-L | 原全3330-row banks，来源checkpoint/hash绑定 | 共享L333 PASS；LCMD后续L未重训 | 157 L333/L525/L973三个原32批次顺序PASS；非三轮连续fit | 完整LCMD重训/曲线NOT_VERIFIED |
| cw_gradient_lcmd32 / M short_sequential CW | 原L0固定尺度/512D CW提取及核心参考PASS | 共享L333 PASS；CW轨迹后续L未重训 | 原数学/当前U/tie/dispatch通过；完整原CW feature轨迹fixture未配置 | 完整CW-LCMD轨迹NOT_VERIFIED |
| gradient_maxdet32 / M all-current-U-ridge1 | 原gradient表示/尺度/reference身份 | 共享L333 PASS；MaxDet后续L未重训 | MaxDet独立原核与反事实bank选择PASS；不冒称原完整选点历史 | 完整MaxDet轨迹NOT_VERIFIED；非K3门控MaxDet |
| kernel_ivr32 / M fixed-reference-universe | 固定原L0+U0 reference成员与顺序 | 共享L333 PASS；IVR后续L未重训 | 原IVR核/固定reference/排序独立参考PASS | 完整IVR轨迹NOT_VERIFIED |
| numerical_hybrid32 / M current-K3-top25-latent-kcenter | 5seed×r0/r1的30原checkpoint frozen推理/latent/ordered32 PASS | **157/L333成员0/1/2真实训练PASS**；其它K3训练状态未测 | 新训三模型实际fullU→uncertainty排序→750 shortlist→member0 latent k-center32 PASS | 完整Hybrid多轮重训NOT_VERIFIED；原L333/L365冻结model validation两点AULC另计 |

每行FULL_READY均false；未执行不因共享recipe或近似分数而变PASS。十五次完整fit含两次独立157/L333，合计十四个不同科学状态，2814epoch全部loss/score/weights精确；validation更差的原结果亦不调整。原数据与输入模型数学没有因精简更改。

NoCW按原协议去除CW梯度距离及相关定义/反馈通道，仍保留原先允许的模型预测分位数；不将其改造成删除所有区间信息的另一种消融。

`free16_cwgradient_lcmd16`仅Scientist V2的历史绘图谱系别名，共享其有限证据，不新增独立case数。paired_v1 CW/NoCW保持独立COMMON_PROMPT版本，真实回放未资格化；不能当实际五seed的单字段因果对照。`uncertainty_gated_maxdet32`是另一个K3 top50门控MaxDet，NOT_IMPLEMENTED/UNKNOWN_CURRENT_NEED，不以普通MaxDet替代。

## 传输与研究扩展

- 11个冻结历史SSE/H2/403/upstream/NoCW版本，原函数96/96离线决策差分PASS；原始raw SSE trace未配置。actual network栈仍SDK Responses，不能标LEGACY_EXACT。
- 在线当前显式有限budget、started-only fail-closed；历史无界重试只离线重放，不自动产生新的付费动作。validated completion sidecar在close前写入，恢复不重复dispatch；未知结果与旧自动重试真实不同，ONLINE_TRANSPORT_LEGACY_EXACT=false。
- No new provider/oracle/test开发读取；所有online science仍NOT_MEASURED。served alias有原receipt，完整model build UNKNOWN。
- NumericalAdvisor仅保留合法FeatureSnapshot的可选接口；独立free32_numerical_guided_v1未注册/无算法，不改现有Prompt。日常必要资源见 [resources](../resources/README.md)。

临时私有manifest要显式授权与配置；未配置的frozen tests返回BLOCKED，不推断原main物理文件不存在，也不声称fresh clone自动拥有私有资源。[运行方式](ARCHITECTURE.md)区分无动作validate、无付费录制回放、真实训练/provider/reveal授权。
