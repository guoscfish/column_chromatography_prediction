# LLM 科学选择与条件规则的证据

**实际验证。** L333 共同 checkpoint 下复算 25 个真 B32、800 个选点事件。已知 L 中同分子严格单因素观测为锚。按每个 seed、轴上所有合法 U–L 锚边的 R0 双端平均潜在响应方差排名，将最低四分位定义为低方差。每个候选有至少一条低方差锚边即计入相应列。未访问候选标签。

| 方法，每组 160 行 | 有严格锚 | 有低方差严格锚 | 新分子上的行 |
|---|---:|---:|---:|
| 历史 A7/M2 | 61 | 3 | 95 |
| 12 月 A7 复跑 | 44 | 12 | 105 |
| Gradient-IVR | 57 | 0 | 45 |
| 固定化学覆盖 | 0 | 0 | 122 |
| Random | 77 | 18 | 28 |

在同一个 U 匹配对照候选，精确控制分子新颖性、每个物理轴有 0/1/≥2 个严格锚，控制 IVR singleton、双端 q50 百分位在 10 点内，单点潜在方差在 15 点内。每个 seed、方法内按冻结批次顺序贪心无放回。历史 A7/M2 的 155/160 个匹配中，低方差锚选中 2 对控制 2；12 月复跑的 154/160 个匹配中，低方差锚选中 12 对控制 7，差异最大的 seed 为 12203（3 对 0）。未匹配 Random 也可形成大量低方差锚。细粒度化学结构、联合选点目的、实际候选响应仍未匹配。 [逐点匹配](../results/physical_selection_matched_covariates_l333.csv) · [逐 seed 汇总](../results/physical_selection_support_seed_summary.csv) · [匹配选择图](../figures/physical_low_variance_anchor_selection.png)

**实际验证。** 旧 A7/M2 的 seed 157 假设 H-loadV2 以已测 10/1 样品量对 V2 +8.14 mL 为锚，提出在 5/1 增加样品量也会使 V2 变晚数 mL。新观测仅为 V2 +0.89、V1 +0.42 mL，假设后来被明确拒绝并归档。成功执行了反例检验，物理假设结果为负。Seed 887 的历史候选 9bbd36c8b484b5609808 明确提出 50→150 µL 检验近乎平坦的 q50，严格 L333 锚为 7caf1db075b91197ba34。该候选的科学理由与条件可核查，固定 IVR 批次替换预计代价约 0.9793%，匹配纠偏收益尚未重训。 [假设版本](../../purellm_protocol_value_audit_20261205/protocol_hypothesis_versions.csv) · [历史替换](../../purellm_protocol_value_audit_20261205/ivr_report.md)

**部分支持。** Task D 的科学 B 臂 480 条验收提议包含 940 条经过验证的证据关系，其中 462 条为严格物理单因素关系，含 402 条 PE/EA、43 条样品量、17 条上样溶剂体积。C 数值融合保留 143/480 条提议，另有 25 条因同组依赖缺失未保留，说明行级接受会改变互补小组。Science Stagewise A1 继承 Task D 实际状态；其后原始 2357 有科学审核失败和另一个补充分支。当前已核查公开科学审查、历史绑定和开发响应，对后续所有轮次的逐条理由和记忆尚缺同等完整的本地支持。 [Task D 科学关系](../results/physical_task_d_scientific_evidence.csv) · [执行处置](../results/physical_task_d_execution_counts.csv) · [Stagewise 2357](../../llm_numerical_revision_stagewise_20261206/SUPPLEMENTAL_2357.md)

**简单规则可解释部分行为。** 历史和 12 月复跑合计 1,280 个已授权反馈锚，按合法严格对照机会 1、2、≥3 分层。在有 ≥3 个机会时，历史前 8 高残差锚得到下一轮严格选择 46/121（38.0%），其余为 68/397（17.1%）；复跑为 50/107（46.7%）对 80/407（19.7%）。复跑中仅有两个机会的层方向逆转。确定性高残差回访规则可产生同类行为。旧版 21/25 批发生结构化假设更新，12 月 A7 复跑 0/25。Task D/A1 采用不同的科学协议。 [逐 seed 机会分层](../results/physical_feedback_rule_strata.csv) · [历史原始协议审计](../../purellm_protocol_value_audit_20261205/protocol_memory_report.md)

LLM 形成、检验和拒绝特定假设的行为可核查。对已控制候选范围、干预强度、覆盖及已观测残差规则之后的独立学习收益，当前判定为**证据不足**。
