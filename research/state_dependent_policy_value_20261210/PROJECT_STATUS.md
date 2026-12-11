# 项目和运行回执核查

## 工作区

任务开始时位于 `main`，与本地的 `origin/main` 跟踪引用一致。HEAD 为 `5f2d3f86ec2e7ed14a599294aad244858d3906d5`，提交时间 2026-12-06 23:44:11 CST，消息为 `Complete supplemental seed 2357 stagewise experiment`。开始时无 tracked 修改或暂存改动。以下六个目录是已经存在的 untracked 研究产物。本轮新增产物单独放入本研究目录。

- `research/lmabo_adaptive_acquisition_20261209/`
- `research/model_misspecification_scientific_al_20261207/`
- `research/numerical_al_v5_training_dynamics_20261208/`
- `research/purellm_followup_20261205/`
- `research/scientific_active_learning_agent_20261207/`
- `studies/active_learning/numerical_al_v5_comprehensive_20261209/`

`research/llm_numerical_revision_stagewise_20261206/` 已由本地 HEAD 跟踪。远端计算档案与 Git 跟踪引用各自核查。

## EIAS 与 IDT 归档

- **EIAS。** 已配置的 42055 SSH 入口按固定主机密钥通过校验。读取 GPFS 的 Task E 正式目录、科学代理历次轨迹、Task D/六臂 L333 及 Historical / Scientific L525 分叉原始回执。默认别名的 42095 端口未通过固定密钥校验，使用同平台已通过验证的 42055 读取共享档案。 [项目计算台账](../../studies/active_learning/numerical_al_v5_comprehensive_20261209/COMPUTE_LEDGER.json)
- **IDT。** 按已有 relay 配置以 `idt-member.eitech.edu.cn:42042` 使用固定主机密钥成功读取 A800 实验目录。截点 2026-12-11 00:28 CST。IDT 的 `publish/` 有 C2、Ensemble-IVR middle、Fusion Core、Fusion FL、Residual seed 12203 的发布完成标记。C2 已发布三个分片，对应 157、887、12203。它们属于另外的数值研究任务。Task E 的主终态与优化重复来自 EIAS。 [IDT 迁移和分片台账](../../studies/active_learning/numerical_al_v5_comprehensive_20261209/COMPUTE_LEDGER.json)
- **反向分叉检索。** EIAS GPFS 的 LMABO `phase0b_20261211` 截至 00:29:52 CST 有 `release_v1` 和 `release_v2` 代码目录。对应本地 admission 是原 Task D 的 L429 状态复核，未在该审计中通过续跑设备资格。可见阶段脚本设计为 Scientific L429 转入数值 IVR。EIAS 已回收并核对五个 IVR 自有 L525 的原数值继续对照，未检出同起点的 Scientific PureLLM 反向选择、揭示与 L557 重训闭合链。 [阶段资格回执](../lmabo_adaptive_acquisition_20261209/gpfs_admission_20261211.json) · [五个反向控制](horizon_reverse_ivr_controls.csv) · [分叉审计](HORIZON.md)

## V5 Task E

| 源预算 | 已完成状态 | 已有正式主拟合 | 当前回执状态 |
|---|---:|---:|---|
| L333 | 5/5 | 60/60 | 正式完成 |
| L653 | 5/5 | 60/60 | 正式完成 |
| L1005 | 5/5 | 60/60 | 正式完成 |
| 合计 | 15/15 | 180/180 | 2026-12-10 14:45:51 CST 主进程成功退出 |

生命周期有独立证据。设计和测试负责实现层。12 月 9 日 `armed.json` 证明队列曾排队。12 月 10 日 11:20:33 取得五 seed 设备资格后认领。首次运行实际封存 24/180 次主拟合，12:16:42 在进入旧预算检查不接受的 L1037 重拟合时退出。12:16:52 使用长期预算包装恢复并保留已封存子回执。14:45:51 完成主拟合，日志共 180 条封存记录。14:46:29 原始产物链校验及正式分析成功。15:10:45 附加优化敏感性完成。24 次附加拟合用于 157、2357 × 三个预算 × IVR / Random × 成员 1/2，另引用原成员 0 的 12 次主拟合。 [执行 jobs 记录](task_e_results/task_e_jobs.tsv) · [主终态](task_e_results/task_e_run_completion.json) · [正式校验回执](task_e_results/receipt.json) · [重复拟合分析](task_e_results/optimization_repeats.csv)

本地重验已回收的有序索引、训练合同绑定、拟合、选点、揭示及发布 CSV 哈希。五个 L333 状态来自 verified Stage A。L653 和 L1005 各五个来自 V3 IVR 自有轨迹归档。原 12 策略角色在三阶段一致。训练拟合用途的现有数据揭示记录与正式结果绑定，原运行和本轮回收均无封存测试标签读取。 [本地重验代码](task_e_inputs.py) · [逐状态来源](menu_results/arm_ledger.csv)

## P1、H1、H2、A1 的真实重训

2026-12-11 自 EIAS 共享 GPFS 直接回收原 `experiment/trajectories` 逐轮元数据。每个新增拟合的前一状态、选择与揭示散列均闭合。L333 启动权重、API 候选请求、工具演示和方法预览不计增量拟合。结果与原 42030 的已验证快照一致。A1 中的自适应工具使用已发生，但 H1 与 A1 的成对结果仍短，当前只有三个种子共享 L365、两个共享 L397。

| 方法 | 157 | 887 | 2357 | 6101 | 12203 | 真实重训 | 最远 |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1 | 0 | 0 | 3 | 1 | 3 | 7/50 | L429 |
| H1 | 3 | 3 | 3 | 0 | 3 | 12/50 | L429 |
| H2 | 10 | 10 | 10 | 10 | 10 | 50/50 | L653 |
| A1 | 0 | 1 | 2 | 0 | 2 | 5/50 | L397 |
| N0 | 10 | 10 | 10 | 10 | 10 | 50/50 | L653 |

[全部新增拟合的回执索引](scientific_progress.csv) · [本地回执重验](verify_scientific_progress.py) · [原进度快照](../scientific_active_learning_agent_20261207/results/42030_paid_trajectories_verified.json) · [N0/H2 L653 已有分析](../scientific_active_learning_agent_20261207/results/n0_h2_l653_42030/summary.json)

## 已完成研究与本轮增量

| 现有研究目录 | 本轮之前已完成 |
|---|---|
| model_misspecification_scientific_al_20261207 | 八类同状态菜单、代理方向、固定 DEV 参考、后验、核漂移、严格物理轴、既有分叉与最小配对设计。 |
| scientific_active_learning_agent_20261207 | 真实 N0/H2 五 seed 短窗口；P1/H1/A1 的部分训练和证据协议；受控训练感知候选、H2 匹配消融及工具资格。 |
| numerical_al_v5_training_dynamics_20261208 | 五 seed × 两预算的三臂 trajectory 重训、五个四臂 guarded 菜单、Adam、线性化、prequential、收缩及批重优化诊断。 |
| llm_numerical_revision_stagewise_20261206 | 科学首批六臂和 Scientific L525 两条固定分支。2357 独立补跑达到 L653，原拒绝另存。 |
| numerical_al_v5_comprehensive_20261209 | 历史菜单回收及代理基线、Fixed-U0、Residual、Ensemble 与 Fusion 专项。Task E 正式产物在 EIAS 而未镜像于本地原研究目录。 |

本轮新增共同状态重新绑定、去重、最佳固定比较、逐 seed 集中度和删一敏感性，恢复并分析已有 Task E 主拟合与优化重复，完成选前信号分层与长期固定分支一致性。所有真实拟合均来自已有执行。 [完整证据与适用范围](EVIDENCE.md)
