# Task A 旧 Prompt 复现资格与消融合同

本任务估计的是同一当前运行合同下，更换完整实发 System Prompt 对开发集学习曲线、科学论证和交付成本的影响。历史曲线只提供背景。旧 Prompt 取常规版 8631 字符，现行对照取 3572 字符。两份均已从真实出站 payload 重新提取并按 UTF-8 哈希核验。当前运行器直接替换文本会在旧版回复上触发格式失败，付费实验须先完成下文的离线兼容检查。

## 实发 System 和来源

|  版本 | 字符数 | 有派发记录 | 未见派发记录 | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| 旧早期通用版 | 8192 | 9 | 0 | `4f5f22e06aa174632d858e154d6b8306026436158a3aa2e3987eae0764b5bd8b` |
| 旧常规版，实验臂 | 8631 | 83 | 7 | `15c3cb96ad70ee0f6be8ed1bb964400e138dd4a3ab3d78ef650c1e5b12293362` |
| 旧 887 R4 定制版，排除 | 9596 | 1 | 0 | `61f4b92ad1013f4ae6181c4774d78e060859bcaa27edec1988f4dc68b8b2b2a0` |
| 新版，对照臂 | 3572 | 26 | 0 | `aa9e1941362be7b47dd5ea847379e51f36ae5729932a3f20b75501be7a231c04` |

旧 8631 字符版是窗口内使用最多的无定制通用版。比 8192 字符版多一段 PE/EA 抄录和格式检查。9596 字符版另加 seed 887 的 C-0249/O-2702 具体答案，包含流速 5→10 mL/min，永久排除出 Task A。全部旧版来源为正式历史提交 `1dbbdee0a732fad48156d957805c6b8a115bc575` 所索引的本机 Mac spool。新版取 `61a5da334eeebca4c5e112c3b06321f558894a6c` 的 Tremend 实发记录。旧 100 条 job 的原文件和请求散列已重算，有派发的 93 条中 28 条有完整正文。另有 6 条历史 GPFS 传输或仅 outbox 记录，单列且未产生已训练批次。新版 26 条请求散列均已重算，均有完整正文。全文、逐行 diff 和复核入口均来自 payload。 [完整四份 System](../purellm_protocol_value_audit_20261205/protocol_system_messages.json) · [逐行 diff](outbound_systems.diff) · [旧 job 和新请求索引](../purellm_protocol_value_audit_20261205/protocol_attempts.csv) · [迁移传输记录](../purellm_protocol_value_audit_20261205/protocol_additional_transport.csv)

```sh
python3 research/purellm_followup_20261205/verify_outbound_systems.py
python3 research/purellm_followup_20261205/verify_outbound_systems.py --format diff
```

## 逐字段变化

| 层 | 字段或行为 | 旧 A7/M2 | 新 A7-baseline |
| --- | --- | --- | --- |
| 科学 | 目标函数 | 整体 V1/V2 预测的边际价值和迁移，明确单凭极端值、大误差、实验趣味或分离最优不足 | 显式 combined NRMSE 公式与固定 L333 端点尺度，联合考虑覆盖、互补与重复 |
| 科学 | 批次策略 | 不固定配额与公式，提交前自查联合价值、重复、对照设计及局部机制挤占 | 不固定公式、短名单或配额，重点为联合边际收益 |
| 科学 | 物理与模型区分 | 详解硅胶洗脱、PE/EA 和 EA 份额、q50、分位交叉、历史误差、流速与试剂非输入字段 | 保留端点、q50、未校准宽度、历史模型状态和流速非输入，精简洗脱与误差解释 |
| 科学 | 反馈和反证 | 主动追查上次结果、支持及反例，延续能改变结论的问题 | 在对决策有实质影响时使用记忆，保留未决机制和不确定性 |
| 科学与工程 | 逐点证据 | 原因与类型化引用为逐点契约，区分单因素、多因素、响应、重复、类比、预测和观测 | `notes` 可省，提交后才逐点核验。新增模型输入层 `model_contrast`、`model_repeat`，并保留物理 `single_factor`、`replicate` |
| 工程 | 主答根字段 | `batch_strategy`、`choices`、`hypothesis_updates`、`feedback_interpretation`、`batch_review` | `candidate_ids` 必需，System 要求 `batch_reason`，解码器容许其缺省，另外三个记忆或逐点字段可省 |
| 工程 | 逐点身份和锚 | `candidate_id`、`molecule_id`、`condition_anchor`、`reason`、`hypothesis_id`、`references`。常规版锚点须逐字抄原 PE/EA | 主机按 ID 补全分子和 PE/EA，缺少目的时记占位，`batch_review` 由主机生成 |
| 科学与工程 | 假设对象 | 两版都允许没有新假设，并保留 claim、版本、状态、置信度、支持及反对 O-ID、未决问题和模型价值。旧版交付数组，可为空 | 可整个省略。`create`、`revise`、`archive`、`reactivate` 同样基于版本记录。引用已激活或本轮创建、重新激活的假设 |
| 工程 | 候选和分子表 | `a7_grouped_tables_v1`。候选先给区间宽度及 novelty 后给六个分位，部分分子近邻信号在组列，负载推导 | `a7_baseline_grouped_v1`。候选先给分位，宽度、novelty、最大相似度和负载均在行，显式列单位与尺度 |
| 工程 | 条件与观测表 | PE/EA、密度、样量、上样溶剂及体积、流速、试剂索引和 4g 柱。观测列随轮次及组列或常量压缩 | 条件含义相同。观测固定列，含两端点、记录类型、采集时预测和误差、采集轮及历史绝对误差 |
| 工程 | 数值显示 | 三位小数和 crossing guard，原条件字符串及最新反馈的关键数值保留 | 相同显示精度与 crossing guard，显式 `initial_L333_scales_ml` |
| 工程 | M2/feedback wire | `latest_feedback` 是独立完整对象数组，同传上轮解释、活跃与归档假设 | `latest_feedback_ids` 指向 O 表精确数值，带同类解释和假设字段。五 seed L333 的有序 333/2997 条 O/C 项核对一致。两版各有 20 个正式后续主请求带上一批 32 条反馈，数值逐条一致 |
| 工程 | 身份与传输 | 请求 `gpt-6.2-astra` + xhigh，窗口内常规完整答卷来自 Token4Research 或其归档恢复，实发 SSE、IPv4 SSE/WS | Tremend `gpt-6.2-astra@effort:xhigh` + xhigh，Responses JSON `stream=false`。完整答卷报告 Astra/xhigh，两套完整归档缺实际后端版本号。两版均 `store=false`、最多 32768 输出 token |
| 工程与干预 | 自动纠错 | 主答、普通局部补丁、整批重答。历史还出现逻辑序号重开、本地恢复及定制科学输入 | 完整状态上增加作用域诊断，锁住有效槽，允许合法化、补足、证据复核或必要时整批重答。窗口内唯一实发补丁替换两个重复 ID 的后出现槽位 |

首答合法率须按原答正文和实际接受规则解释。旧为 19/25 可直接接受，历史容器 `first_decision` 的 24/25 包含部分恢复后的首判。新为 24/25。旧版 887 R3 格式变更后整批重答，R4 有定制内容，12203 R2 普通重答替换 24 点。另有候选不变的本地恢复。判定表、实际 user 字段顺序、锚点与预测显示差异见证据表。 [协议与干预审计](../purellm_protocol_value_audit_20261205/protocol_report.md) · [实发字段顺序](../purellm_protocol_value_audit_20261205/protocol_payload_schema.json) · [L333 同状态 payload](../purellm_protocol_value_audit_20261205/protocol_l333_payload_parity.csv) · [逐轮证据](../purellm_protocol_value_audit_20261205/protocol_rounds.csv)

## 配对运行合同

- 五对 seed 为 157、887、2357、6101、12203。各臂从同一份真实 L333 权重及有序 L/U 起步，五轮 B32 到 L493，共 50 个接受批次和 50 次正式拟合。训练和预测使用同一物理 A100、软件、数据/图缓存、split、端点尺度、训练合同、固定初始化、epoch 选择规则及 RNG。各轮冷启动拟合，初始 checkpoint 用于第一次选点。按 seed 和轮交错发出配对请求，固定顺序并记录供应商响应标识与可用版本字段。 [当前运行归档](../../reports/purellm_a7_baseline_rerun_20261202/README.md)
- 两臂固定 Tremend Responses JSON、`gpt-6.2-astra@effort:xhigh`、xhigh、`stream=false`、`store=false`、`max_output_tokens=32768`。固定现行候选数据格式、M2 实现、全量有序候选和反馈数值精度。L333 除第一条 System 的内容外，逐字核对出站 body 一致。后续同一冻结状态的双臂序列化仍须满足这一不变量，实际各臂 M2 和候选内容随自身选点、观测和假设更新自然分化。每次请求将状态、System、payload、snapshot 与 validator/repair 版本绑定并保存。
- 现行 `baseline_protocol.decode_plan` 只接收 `candidate_ids`。离线输入 27 份有完整正文的旧逻辑 0 JSON 物理答复，全部返回 `expected a candidate_ids array`。25 个新版首答均通过此解码步骤，其中 24 个通过后续接受校验。拟增加统一入站解码层，按回复形状处理两种主答，两臂使用同一份代码。现行对象走原解码。旧对象只做透明结构投影，保留候选顺序、理由、假设、引用 IDs、原始分子与锚和自评。检查原始分子与 PE/EA 主张，错误进入现行诊断。可等价表示的引用映射到现行 `id/use/axis` 并做同一语义校验。旧 `condition_response`、`multifactor_contrast` 等不可无损表示的关系须有显式诊断，交由模型在当前修复作用域内澄清，禁止主机静默改写或删除。先做真实归档输入兼容检查，保留逐条投影和损失回执。 [当前 wire](../../studies/active_learning/pure_llm_v3_20261124/pure_llm_v3/baseline_wire.py) · [当前解码与修复](../../studies/active_learning/pure_llm_v3_20261124/pure_llm_v3/baseline_protocol.py)
- 使用同一 `assess`、`repair_scope`、`repair_message` 和 `apply_patch`。仅当前规则决定可编辑的槽和内容。整批重答调用同一模式，由共同入站层按所回的主答形状处理。旧 System 缺少新版的“遵从修复模式”一句。若需一行共同的修复路由或 wire 说明，通过相同 user 文本提供给双臂，并单独标明该预先冻结的运行环境。永久禁止旧人工答案、传输故障复刻、缓存旧回复作为新回复、手选替代、按效果延长预算或恢复已拒批次。 [现行主循环](../../studies/active_learning/pure_llm_v3_20261124/pure_llm_v3/runner.py)

入站投影以槽位为单位，保留重复候选各自的原理由，避免先按 `candidate_id` 去重而误合并后续诊断。`batch_strategy` 映射为 `batch_reason`，`reason` 映射为 `purpose`，`hypothesis_id` 和 `hypothesis_updates` 原样传递。`single_factor_contrast`→`single_factor`，`replicate`→`replicate`，`cross_molecule_analogy`→`analogy`，`prediction_comparison`→`prediction`，`observed_evidence`→`observed`，引用种类和轴仍须与事实一致。`batch_review` 作为原答取证字段保留，主机仍按现行入口生成运营记录。历史引用的严格物理语义与新版模型输入轴不同，投影不得把物理多因素关系自动改成模型单因素。 [现行证据编译与补丁作用域](../../studies/active_learning/pure_llm_v3_20261124/pure_llm_v3/baseline_protocol.py#L105)

开跑门槛为五 seed L333 双臂 payload 的 System 之外字段完全一致、当前解码与修复归档重放等价、旧主答离线重放的候选顺序和合法科学语义可审计地保留、整批重答及当前补丁形状通过两臂同一约束、回合停止和计费模拟通过。离线测试至少覆盖真实旧 R0、后续反馈、锚点错误、重复 ID、模糊关系、假设更新和作用域越界。若共同解码无法保持当前修复或某个 System 必须改字才可运行，暂停严格原文合同。另行批准后可测两份 System 中的科学指令差异并固定共同输出段，结果标注为另一个消融。原文合同把旧文本内科学指令、工程要求及其交互一并纳入处理效应。

## 指标与结果判定

以五个 seed 为配对单位，预先固定开发集与 L333 总体标准差。主指标为 L333–493 trapezoid AULC 除以 160。报告六个预算点及终点 combined NRMSE、两端点 RMSE、逐 seed 差值、均值和最差 seed。缺轮的 AULC 和端点记缺失，同时列已完成批次、阻塞和实际支出，不补齐。预设实用阈值为旧 System 平均 AULC 降低至少 0.01、至少四个 seed 改善，且平均终点不恶化。五对方向和幅度均报告，探索性区间不替代逐 seed 数据。

- 科学过程报告原始及最终有效的假设创建、修改、归档、再激活、支持和反对证据数。分母区分可读首答、接受批次、有反馈批次。前批反馈引用按精确 O-ID 与有效关系计数，另报不依赖文字引用的实际严格对照和对高残差反馈锚的覆盖。 [现有口径](../purellm_protocol_value_audit_20261205/protocol_memory_report.md)
- 选点信息价值报告选前 Current-U Gradient-IVR 批风险减量相对同状态可得的 IVR B32、逐点 singleton 分位、分子与条件覆盖、新分子与严格物理对照数。禁止为评分提前揭示候选真实标签。L333 可做同状态对照，后续分别与自身状态基准比较。观测训练后 NRMSE 改善并列报告。
- 合法率逐层报告已派发首答、完整且身份合格首答、原生格式合规、共同校验首答通过、修复后通过及选点级合法率。成本按每个物理请求与账本匹配，含失败、超时、缓存与修复。列缓存、推理及计费 token、quota、实际结算金额或缺失原因，并分开报告 API 等待、选点分析、训练时间。历史人工修复造成的差异留在原审计。

## 计费和计算上限提案

2026-12-02 Astra 历史对照的 26 次请求已对账，计费输入 6545235、输出 214361 token，共 23.595898 gateway 单位。用该 26 条的逐请求账本反推每百万未缓存输入、缓存输入、输出分别为 3.20、0.16、16.00 单位，逐请求重建误差不超过 0.4 原始 quota。此为当时经验费率。旧配方的 28 个完整回复仅有供应商用量，平均输出约 14.38k token，失败账单缺失。 [已对账记录](../../reports/purellm_a7_baseline_rerun_20261202/SPOOL_ARCHIVE.md) · [新旧历史尝试成本](../purellm_protocol_value_audit_20261205/longitudinal_attempt_cost.csv)

| 情景 | 请求与计算 | 估计 |
| --- | --- | --- |
| 两臂均顺利 | 50 首答加最多约两次修复的作业量，单请求输入按 255k，现行/旧稿输出按 8.25k/14.38k，无缓存 | 约 49.9–51.8 gateway 单位 |
| 保守申请上限 | 每臂最多 32 次物理派发，现行每批仍至多 3 个逻辑回复、每逻辑至多 2 个物理尝试。按每次 375k 输入和 32768 输出、无缓存估算 | 最坏约 110.35 单位，申请封顶 **112 单位**，每臂 56。未核实启用日费率、额度换算和服务上限前不得派发 |
| 拟合 | 50 次，现行历史窗口约 40.4 秒/次 | 约 0.56 A100 GPU·小时，预留约 1 小时 |
| 选点信息价值 | 至多 45 个不同选前状态的 IVR 梯度 bank，L333 两臂共享，同卡 290–325 秒/bank | 约 3.6–4.1 A100 GPU·小时，另计诊断和 I/O |

批准后先冻结共同运行器和预算锁。预派发逐次预留最坏账额，账本不可及时确认时使用批准上界扣留预算。达到任一臂调用或金额上限即停，记录该臂进入不可配对的预算点。上限约束应对两臂一致，按独立授权确认额度和可换算的实付金额。当前阶段付费请求和新训练均为零。
