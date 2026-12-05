# PureLLM A7/M2 与 A7-baseline 协议差异

窗口为五个共同 seed 的 R0–R4，即 L333→L493。旧结果取正式 L1485 归档提交 `1dbbdee0a732fad48156d957805c6b8a115bc575`，新结果取 V4 分支提交 `61a5da334eeebca4c5e112c3b06321f558894a6c` 的 12 月 2 日 Astra/xhigh 归档。旧协议的前五轮全部来自 Token4Research 或该站已生成答卷的本地恢复。新版全部走 Tremend。早期 Sol/max 是单独尝试，未形成可比较的已训练 B32。[原始重跑归档](../../reports/purellm_a7_baseline_rerun_20261202/SPOOL_ARCHIVE.md) · [旧版干预审计](../../reports/PURELLM_A7_EXTERNAL_INTERVENTION_AUDIT_20261130.md)

新版 24/25 首答合法。按旧版独立干预审计逐批追溯首份可审查正文，旧版为 19/25。若直接使用旧运行容器末端保存的 `first_decision`，旧版也显示 24/25，因为部分恢复容器从已格式修正的首判重新记起。按真实协议回溯，旧版 R0 五条首答全通过，而新旧首批的学习收益已经出现差异。R1 以后，旧版的回答可审计到逐点设计和反馈引用，新版大多数回答只交付 ID 与批次概述。[逐轮决定、路径和拟合](protocol_rounds.csv) · [实际请求索引](protocol_attempts.csv)

## 实际发出的消息

旧版在 100 条窗口内 Mac job 上逐条核对了归档内的 job 文件 SHA-256、请求 ID、规范化 payload SHA-256。93 条有派发记录，28 条有完整 Astra 答卷并过桥，65 条已派发但无完整正文，7 条无派发记录。另有 4 条旧 Sol 测试的历史传输失败和 2 条仅 outbox 的 GPFS 记录，无已训练 B32。新版 26 条实发 payload 按归档散列逐条重算，26 条均收到完整正文。[Mac 与新请求索引](protocol_attempts.csv) · [额外 GPFS 记录](protocol_additional_transport.csv)

| 项目 | 旧 A7/M2 | 新 A7-baseline |
|---|---|---|
| System 的优化目标 | 强调标签对整体 V1/V2 预测的边际学习价值、可迁移性和批次联合自审，详细界定采集时误差、原始区间宽度和不同层次的科学证据 | 明示 combined NRMSE 公式和冻结尺度，要求联合批次边际收益、覆盖和互补，保留物理条件与模型输入的区别，科学细节和批次自审条文较少 |
| System 的科学记忆指令 | 要求读近期变化、支持及反例、延续可能改变结论的科学问题，声明假设可选，并在 JSON 中交付可为空的更新列表 | 要求在实质影响决策时使用 memory，可写未解机制，`feedback_interpretation` 和 `hypothesis_updates` 是可省略字段 |
| 主答 schema | `choices[32]` 每条包含 `candidate_id`、`molecule_id`、实际条件锚点、短理由、假设 ID 或 null、类型化引用，另有 `batch_strategy`、`feedback_interpretation`、`hypothesis_updates`、`batch_review` | 核心是有序 `candidate_ids`，Prompt 要求简短 `batch_reason`。解码器只要求 `candidate_ids` 键，模型可选择提供 `notes`、`feedback_interpretation` 和 `hypothesis_updates` |
| 条件与关系 | 模型手填 `reference_id`、种类、关系、必要的 `changed_axis`，校验分子 ID、逐点理由、锚点和物理对照 | 运行端从候选映射填分子和 PE/EA 锚点。模型给可选 `id/use/axis` 后，运行端按实际条件和模型输入判定关系。可表达物理 `single_factor`、模型 `model_contrast`、物理 `replicate` 和模型 `model_repeat` |
| 主答后运行时记录 | 逐项校验模型明确提交的选择、科学关系和假设证据 | 选点入池与去重强校验。只有提交 note 才校验该点的科学关系。未给 purpose 时落盘占位文字，每轮 `batch_review` 由运行端生成 |
| 修复 | 主请求、局部补丁、整批重答。另实际出现重开逻辑 0、定制事实输入和归档恢复 | 同完整状态附诊断，优先限定原选点和目标槽位。作用域可分别授权替换无效 ID、复核证据或补足缺失点，超长等情况整批重答；唯一实发补丁只替换两个重复 ID 的后出现槽位 |
| 实发 system 变体 | 三种。8192 字符原版，8631 字符版增加锚点只抄原始 PE/EA 字符串等指令，9596 字符版再加 887 R4 流速定制指令。对应 9、90、1 条 Mac job | 26 条 system 逐字相同，3572 字符。修复增加第三条 user 消息，描述限定槽位、现有理由和诊断 |
| 服务与身份 | 100 条 Mac job 请求 `gpt-6.2-astra` + xhigh，实发封装为 Responses SSE、IPv4 SSE 和一条 IPv4 WebSocket。28 个完整归档答卷均报告 Astra/xhigh | 26 条为 `gpt-6.2-astra@effort:xhigh` + xhigh、Responses JSON，均报告 `gpt-6.2-astra`。归档模型身份为 Astra/xhigh。两套完整回复均缺实际模型版本号 |
| 调用参数 | `store=false`，最多 32,768 输出 token | `store=false`，最多 32,768 输出 token，`stream=false` |

旧 887 R4 定制 system 为 C-0249/O-2702 提供了具体事实和正确字段，唯一改变的条件是流速 5→10 mL/min。旧 887 R3 因通用格式指令更新后重跑，32 个候选全部改变。旧 12203 R2 的普通全批重答换入 24 点。旧 157 R3 和 6101 R2/R4 在本地恢复格式或引用结构，三批完整保留原有候选和顺序。157 R3 把一项的引用种类按原 ID 恢复为 observed，原理由与关系保留。新版 12203 R4 两个重复 ID 为 C-3077、C-2743，运行端锁住其他 30 个槽位，修复到 C-0367、C-0144。[实发 system 全文](protocol_system_messages.json) · [新版解码和修复](../../studies/active_learning/pure_llm_v3_20261124/pure_llm_v3/baseline_protocol.py) · [旧版干预审计](../../reports/PURELLM_A7_EXTERNAL_INTERVENTION_AUDIT_20261130.md)

## User 消息、候选可见性与字段顺序

| 字段 | 旧 A7/M2 实发 | 新 A7-baseline 实发 |
|---|---|---|
| 数据范围 | 分子分组 `a7_grouped_tables_v1`，全部已观察行及可选池行 | `a7_baseline_grouped_v1`，范围与旧版同定义 |
| 候选字段顺序 | ID、条件、V1/V2 区间宽度、condition novelty、六个端点分位。组列给 max similarity 与 molecule novelty，负载由密度×样量推导 | ID、条件、六个端点分位、V1/V2 区间宽度、condition novelty、molecule novelty、max similarity、显式 loading amount |
| 观测字段 | R0 行给 ID、条件和两实测值，record kind 与若干信号用公共常量表达。后续有采集时预测、误差、采集轮次和历史误差，依情况挪到组列或行常量 | 固定顺序给 ID、条件、两实测值、record kind、采集时预测及误差、采集轮次、历史绝对误差、novelty、区域相似及负载。R0 尚无采集时反馈数值 |
| 实验条件 | PE/EA、密度、样量、上样溶剂、上样溶剂体积、流速、reagent 索引，固定柱规格 Silica-CS 4g。reagent 给 CAS、名称、纯度原值、比例和类型 | 相同条件与 reagent 字段，新增显式条件单位、端点与描述符单位。两边都有 EA 分数映射、原始数字表示规则以及分子 SMILES 和五个描述符 |
| M2 | 最新反馈是单独完整对象数组，带可直接读的已测 ID、端点、采集时预测和误差 | 最新反馈只列 O-ID，精确数值放在全量 O 表的对应行；继承同样的上轮解释、活跃和归档假设入口 |
| 精度 | 三位小数显示，保留会被舍入掩盖的交叉；O 实测和最近反馈的关键数值保留原值 | 同样三位小数及 crossing guard；额外显式列出 `initial_L333_scales_ml` |

五个 L333 状态的 C/O ID 集合与展开顺序逐项相同，分别为 2997/333 行。分子组 ID、逐行条件、实测标签一致。五个 seed 重新推理后的预测文件散列不同，比较实发 q50 时最大差 0.001 mL。显示数字中极小的显式/派生加载量浮点差异最大约 3.9×10⁻⁸ mg。没有候选预筛选、截断或候选行重排的证据。新增列和独立 feedback 对象改为表内 ID 跳转，会改变 token 长度和信息位置。[L333 展开与链路核对](protocol_l333_payload_parity.csv) · [实发字段表](protocol_payload_schema.json) · [新版 wire 实现](../../studies/active_learning/pure_llm_v3_20261124/pure_llm_v3/baseline_wire.py)

## 训练和计算的可比性

- 五个旧 L333 权重来自 RTX 3090，新版复用同一权重、ordered U、数据资源、split SHA 和固定端点尺度，在 A100-SXM4-80GB 重新推理。起点 combined NRMSE 最大绝对差 6.2×10⁻⁸。五 seed 均使用 416 行开发验证。固定尺度为该 seed 原始 L333 两个端点的总体标准差，分母用 ddof=0。[L333 资产核对](protocol_l333_payload_parity.csv)
- 25 个轮次配对的初始化 seed、初始化权重 hash、split hash 和验证 ID hash 全部相同。两边采用 458,952 参数 QGeoGNN v2、从固定初始化重训、Adam 0.001、批量 2048、最多 1000 epoch、耐心 100、V1/V2 等权、开发 combined NRMSE 选 checkpoint。旧 25 次拟合为 RTX 3090，新 25 次为 A100-SXM4-80GB。设备型号与选中记录共同变化，因而运行结果的差值需保留训练设备这一解释。[逐轮拟合账本](protocol_rounds.csv) · [冻结拟合配置](../../src/qgeognn_al/active_learning_v2/benchmark_protocol.py)
- V4 Phase D 封存重放确认有序旧 B32 与原旧首批完全相同，五个 seed 的训练 ID、验证 ID 和初始化 hash 都匹配原旧 L365。旧真实轨迹首次拟合平均 NRMSE 为 0.663569，V4 A100 重放旧 B32 为 0.650394，新版 A100 首批为 0.691781。新对旧重放落后 4/5，平均差 +0.041387。V4 收据有物理 GPU UUID，12 月 2 日新版归档只证明设备型号，所以该桥接支持早期选点质量的解释，物理卡级的严格配对尚缺新版收据。[五 seed 首批桥接](protocol_phase_d_first_batch.csv) · [V4 Phase D 运行合同](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/receipts/completed_v4/phase_D/contract.json)
- 两边 25 次拟合累积训练时间分别约 990 和 1009 秒。旧 28 个完整回复的供应商报告 token 总计输入 6,699,498、输出 402,555；新版对应 6,545,235、214,361。旧记录缺失败请求的可比计费账单，不能将完整答卷 token 总额当作全运行成本。新版 26 个匹配计量请求共 23.595898 quota 单位，原始 API 时长累积 5401 秒。耗时是尝试累积值，并行派发时不等于工作流墙钟。[运行尝试](protocol_attempts.csv) · [新版网关对账](../../reports/purellm_a7_baseline_rerun_20261202/SPOOL_ARCHIVE.md)

首答可执行性改善同时包含更容易交付完整正文、模型较少承担结构化字段、host 补齐身份和锚点等因素。两边实际回复都报告 Astra/xhigh，代理从 Token4Research 换至 Tremend，后台模型指纹和等状态等 Prompt 的跨站对照缺失。现有证据支持区分传输、回答契约和训练设备的变化，无法估出它们各自对 L493 的贡献。

## 复现

从仓库根目录执行 `python3 research/purellm_protocol_value_audit_20261205/protocol_audit.py`。脚本从两个固定 Git 对象读归档，并按官方答卷索引读取 `~/.config/purellm` 中的失活历史 job 文件，可用 `--spool` 指向等字节副本。输出保留散列、原 system、字段结构、审核依据和逐点派生表。旧实发完整用户表和已核实的反馈值仍在原始受控位置。[复现脚本](protocol_audit.py)
