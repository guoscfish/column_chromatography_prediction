# LMABO 正式论文与实现映射

正式版本为 Ngo、Phan-Trong、Nguyen、Gupta 与 Venkatesh 的 ICLR 2026 论文。官方仓库 main 经 GitHub API 和 SSH 核对为 `b1671f5ad79f5fdbe77d4d549caeb8ad28a6f681`。本研究复现其“LLM 选采集策略，由被选策略生成实验”的决策层。论文的原 BO 数值成绩未在本轮重跑。 [ICLR 正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1b7a29fe9759d4c9d23f78738e40b42-Paper-Conference.pdf) · [官方固定提交](https://github.com/giang-n-ngo/lmabo/tree/b1671f5ad79f5fdbe77d4d549caeb8ad28a6f681)

| 项目 | 正式论文与公开实现 | QGeoGNN 本研究 |
|---|---|---|
| 决策和候选集合 | Algorithm 1、App. A/C。12 个 AF 为 PI、LogPI、EI、LogEI、UCB、PosMean、PosSTD、TS、qKG、qPES、qMES、qJES。后四个用 batch AF 实现，实际 q=1。主循环让 LLM 返回一个 AF，再只执行该 AF 的优化 | 决策结构直接对应。一轮只选 S 或 N，并调用该专家生成整个 B32。数值辅助研究四专家 Current-U IVR、Hybrid K3、Core-set、CW-LCMD 仅预留。 |
| 目标 | 逐次调用黑箱得到标量目标，关注当前最优值与 simple-regret 曲线，跨问题评估用 AUC/rank 等读数 | 必要改造。固定 L333 尺度的双目标原始 combined NRMSE、标准化 AULC 与端点为主。无需定义最优保留体积。 |
| LLM 实际输入 | 初始说明任务、AF 名称、状态字段及输出格式，建立会话并等待确认。后续摘要包括已评估样本数、剩余迭代、搜索维度、观测目标最小/最大/均值/标准差、incumbent、最近观测点距此前点的最小归一化距离、GP 长度尺度统计与输出尺度。主实验 Gemini 2.5 Flash，也比较 GPT-4o mini 与开放模型 | 结构化状态与固定策略名直接对应。状态含预算、公开 X 覆盖、模型预测、已揭示 prequential 残差信息与科学检查，主要版本隔离开发反馈和封存测试真值。事实值 JSON 校验为本研究新增。 |
| 模型状态 | 每轮使用 BoTorch GP 重拟合，论文使用 Matérn 5/2；长度尺度代表核的各维平滑性，不同于后验方差。距离相对定义域归一化。LLM 不接收 GP 样本表 | 必要改造。QGeoGNN q50、latent/化学距离、覆盖、若可资格复用的 Jacobian 诊断。保留现有建模与数值算法，q90−q10 记为 predicted span。 |
| 历史与剩余预算 | 更新摘要随每轮调用进入既有会话，之前的摘要和 AF 答复提供可比较的 incumbent 变化。没有单独的完整逐步 reward 向量。托管开放模型达到上下文限制会裁剪较旧消息 | 本研究以版本化状态和已核实收据记录专家历史与观测反馈。残差来自已选行，依赖采样支持。S 内部保留科学推理和 M2 历史。 |
| 避免反复低效 | 在提示中要求避开未能改善 incumbent 的 AF。AB4 移除此指令，重复低效 AF 更常见。代码没有强制 AF 黑名单或禁用期 | 不把已选行残差解释成策略 reward。v1 允许每轮重判，拟以授权反馈和状态证据触发重判。单独研究移除提醒对行为的影响。 |
| 默认与失败处理 | 默认 UCB。无效简称或空回复可回退到 UCB。API 限流路径最多 10 次尝试并退避，耗尽时返回失败哨兵并停止主循环。开放模型异常也可返回哨兵。公开 API 解析对单独的有效简称有未初始化解释变量问题，外层异常处理后保留 UCB | 新增冻结、风险及复核条件字段，拒绝伪造数值与非法策略。控制器同载荷恢复和 N 回退从日志可追溯。专家 S 仍按原科学验收规则。 |
| 消融 | 表 2 AB1–4 为剩余预算、GP 特征、最短距离、避免重复失败指令。还有不同模型、任务先验文本、单字段状态扰动，以及自适应 portfolio 的三 AF curated 补充比较，仓库另有 AB5 三 AF 敏感性路径 | 同权限预算/反馈/模型消融、科学状态消融和复用状态诊断均为后续新增，未运行。 |
| 隐含优化信息与评价 | BO 执行端掌握定义域 bounds 和真实黑箱调用。部分 AF 依赖当前观测最优值，已观察 incumbent 进入提示，真实最优值用于计算遗憾，未知时论文用各方法找到的经验最优。默认提示没有真最优值、反事实 AF 成绩或完整输入矩阵。可选 context 明示部分任务信息与景观先验。实现额外在预算结束后尝试让模型猜函数，开场确认及结尾问答均会带来 API 开销 | 无目标 incumbent、无真实最优值、无额外 GP。控制器只接收已授权的观测和汇总，Phase 1 的反事实开发成绩隔离至决策冻结后。 |

实现核查位置为 `_construct_prompt`、`optimize`、`ConversationHolder`、`fit_gp` 与 `bo_single_iteration`。论文 §4、§5、Appendix A–G 对应算法、消融、成本和扰动。 [lmabo.py](https://github.com/giang-n-ngo/lmabo/blob/b1671f5ad79f5fdbe77d4d549caeb8ad28a6f681/lmabo.py) · [llm_helper.py](https://github.com/giang-n-ngo/lmabo/blob/b1671f5ad79f5fdbe77d4d549caeb8ad28a6f681/llm_helper.py) · [run.py](https://github.com/giang-n-ngo/lmabo/blob/b1671f5ad79f5fdbe77d4d549caeb8ad28a6f681/run.py)

固定提交有一处消融入口差异。`run.py` 会向消融子类传入 `api_type` 和 `context_component`，子类构造函数均未声明。该子类向基类传初始提示时还占用了 `ops_model_name` 位置，基类仍构造第 0 项完整初始提示和完整合法集合。由此，原 CLI 无法按表 2 直接重跑，AB4 的提示移除与 AB5 的候选限制也需要先修正构造参数。以上为静态实现核查，表 2 保留其发表口径。合成实验初始点由 seed 确定的 scrambled Sobol 序列在 bounds 内生成。 [消融子类](https://github.com/giang-n-ngo/lmabo/blob/b1671f5ad79f5fdbe77d4d549caeb8ad28a6f681/lmabo.py#L371) · [调用方](https://github.com/giang-n-ngo/lmabo/blob/b1671f5ad79f5fdbe77d4d549caeb8ad28a6f681/run.py#L186)

公开主循环从第二次决策起有 GP 信息时滞。`bo_single_iteration` 在新观测进入时先返回采集前拟合的 GP，所以下一次提示的观测统计含最新标签，GP 超参数对应上一轮采集前的数据。新 AF 确定后，执行端会基于当前完整观测重新拟合 GP，再优化该 AF。TS 和 qPES 使用定义域内的 Sobol 候选，其他 AF 走多启动 `optimize_acqf(q=1)`。本研究的模型摘要绑定当前 checkpoint，任何缓存显式标明资格与来源。 [BO 执行代码](https://github.com/giang-n-ngo/lmabo/blob/b1671f5ad79f5fdbe77d4d549caeb8ad28a6f681/baselines/bo_helpers.py#L131) · [摘要更新](https://github.com/giang-n-ngo/lmabo/blob/b1671f5ad79f5fdbe77d4d549caeb8ad28a6f681/lmabo.py#L332)

本研究新增机制包括独立完整 B32 的 S/N 策略门控、Light State 信息预算、同 checkpoint 反事实、可审计科学记忆转接和决策先于结果的回执。严格科学协议与 Current-U 优化通过原项目代码复用。 [冻结合同](PROTOCOL.md) · [状态定义](STATE_SCHEMA.md)
