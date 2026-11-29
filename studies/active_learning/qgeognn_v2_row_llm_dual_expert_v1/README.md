# 双专家主动学习

`free_llm32_dual_expert_v1` 由独立的 Chemistry Scientist 和 ML Scientist 提建议，Scientific Planner 选择完整的 32 个样本。各角色共享完整候选池，采用无配额的选样规则。

截至 2026-10-22，seed 157 已通过 L1005 验收，共完成 21 批。Seed 6101 在完成 6 批、达到 L525 后因供应商连接故障停止。该比较的两种子共同预算为 L525。[最终核验与验证曲线](../../../reports/dual_expert_two_seeds_to1005_20261021/verified_final_status.json)

选样与反馈沿用 Scientist V2 的完整候选池流程。每个角色一次收到全部合法候选和已观测记录，使用无损列式编码。两个 scientist 的对话互相独立，planner 额外收到本轮两个专家的 memo。下一轮三个角色均收到历史选样方案、假设、理由和专家 memo，以及最近 32 个实测结果及预测误差、历史最大误差记录和所有已选 ID。

状态重建、CW 诊断特征、预测、冻结、标签揭示、同初始化重训和 checkpoint 规则复用 `scientist_lifecycle` 与原 Scientist 训练/预测组件。每批全部 32 个 ID 和测量前预测冻结之后才揭示标签；验证标签仅供训练选 checkpoint，测试标签不进入 LLM 或试跑报告。每个角色最多三次格式纠正，网络重试和成本记录沿用原 transport。

首次完成的两轮试跑保存在 `revisions/full_pool_feedback_schema_20261011/`。最早一次试跑因共享文件恢复而中断，详见 `revisions/full_pool_feedback_20261010/interruption.json`。独立生命周期模块维护与 Scientist 冻结协议的兼容性。代码变更使用新 revision。检查点和训练历史存于忽略的 `runtime/`，输入、角色对话、冻结及反馈用于审计。

## 两seed扩展（2026-10-14）

本轮目标为两个种子各到 L813。Seed 157 继承 L621 的九批记录，seed 6101 从 L333 开始。两条轨迹分别使用 GPT-6.1-sol / xhigh，沿用提示词、选样、标签揭示与训练规则。L1005 扩展的实际结果见上方最终核验。

## L621 扩展（2026-10-12）

Seed 157 从 Astra / high 试跑改用 GPT-6.1-sol / xhigh，先完成 L429 和 L461。L461 的验证 NRMSE 为 0.687444。每日额度限制中断了当时的 L493 尝试，后续在 L621 扩展中完成该批。[L461 比较与成本](revisions/sol61_xhigh_from429_evidence_repair_20261011/reports/seed_157/free_llm32_dual_expert_v1/rounds_04/README.md)

`sol61_xhigh_from397_20261011` 记录 memo 格式失败。`sol61_xhigh_from397_repair_20261011` 保存一次额外格式修复及 L429 拟合。L461 修订保存 planner 引用证据的修复来源、有界额外回答和成本。解释这条轨迹时需计入 Astra / high 与 Sol / xhigh 的混合前缀。

`sol61_xhigh_from461_to621_20261012` 继承四批历史，新增五批共 160 条标签。L493、L525、L557、L589 和 L621 的验证 NRMSE 依次为 0.676554、0.649321、0.633334、0.616287、0.597021。核验覆盖协议、源文件、9 批共 288 个唯一选样和检查点哈希。该比较使用单种子混合模型轨迹和开发验证集。[曲线、同预算对比和成本](revisions/sol61_xhigh_from461_to621_20261012/reports/seed_157/free_llm32_dual_expert_v1/rounds_09/README.md)、[完成回执](revisions/sol61_xhigh_from461_to621_20261012/execution_status.json)

已完成运行的复现命令（累计9批，继承前4批）：

```sh
/Users/fish/miniforge3/envs/fish/bin/python -u scripts/studies/run_qgeognn_v2_row_llm_dual_expert.py run --seed 157 --rounds 9 --start-round 4 --revision sol61_xhigh_from461_to621_20261012 --model gpt-6.1-sol --reasoning-effort xhigh
```

## 历史两轮试跑与运行说明

```sh
/Users/fish/miniforge3/envs/fish/bin/python scripts/studies/run_qgeognn_v2_row_llm_dual_expert.py run --seed 157 --rounds 2 --revision full_pool_feedback_schema_20261011 --model gpt-6-astra --reasoning-effort high
```

基础 CLI 默认使用 `responses`、`gpt-6.1-sol` 和 `xhigh`。复现历史两轮协议时显式指定 `--model gpt-6-astra --reasoning-effort high` 并使用原供应商配置。`--rounds 2` 执行 L333→L365→L397 两批，重跑时复用已有的冻结选样与拟合。`--round` 是从零开始的单步轮号，`--rounds` 是 `run` 和 `report` 的累计轮数。基础 CLI 支持 15 批至 L813，L1005 扩展使用单独的续跑入口。

## 历史两轮结果（333→397）

两轮已完成：333→365→397，新增64条标签、两次同初始化再训练，无新test评价。双专家验证集NRMSE为0.853887→0.841029→0.762186；397端点优于free的0.786118与Random32的0.851246，仍弱于CW16+LLM16的0.704643和CW32的0.713259。两轮validation AULC为0.824533，未优于free的0.802251；因此尚不支持双专家整体优势。

[完整结果、对比图和成本](revisions/full_pool_feedback_schema_20261011/reports/seed_157/free_llm32_dual_expert_v1/rounds_02/README.md)。对照均复用历史同seed、同分割和同训练规则的fit audit，无新增对照拟合。

首轮planner的共识/分歧返回文字列表，旧validator只接受字符串，导致两次额外格式纠正。揭示标签前修复为兼容非空文字列表，并冻结独立revision；重放最早合法的原始回答，内容与32个ID不改，不按效果挑选回答。输入/响应与代码迁移来源记录在 [schema_migration.json](revisions/full_pool_feedback_schema_20261011/schema_migration.json)。有效角色回答6次，含两次额外格式回答共8次provider回答、3,704,920 tokens；失败格式成本未丢弃。2026-10-10的429记录保留为历史状态。

72项相关测试通过，包括格式兼容、合成两轮freeze→reveal→fit→feedback、历史方案与测量反馈传递、独立专家上下文、重放、篡改检测和标签访问边界。旧冻结Scientist代码保持不变。

局限：单 seed、两轮、探索性验证集比较；双专家增加模型调用和上下文，结果不单独识别化学知识的因果贡献。

- [设计说明](../../../docs/research/LLM方案沿革.md#记录-1)
- 原草案未提交文件 hash：`draft_provenance/source_manifest.json`
