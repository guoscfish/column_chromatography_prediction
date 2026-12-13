# 12 月 12 日档案审计

本地在 main，工作开始时无已跟踪文件改动，七个既有未跟踪研究目录保留。两次 git ls-remote 与本地 tracking 一致。main 为 `5f2d3f86ec2e7ed14a599294aad244858d3906d5`，研究分支 `codex/scientific-active-learning-20261207` 为 `530ca6e5da3d6bb6cfd0191bd5cab24064eafe6d`，其中 src、scripts、两个 llm_numerical 目录与 main 无差异。五个重点研究目录对 main 含未跟踪内容，逐项核对研究分支的 768 个 Git blob，全部本地文件存在且摘要一致，见 [核验日志](logs/branch_audit.log)。旧 LMABO 审计写的 df737eb2 早于当前引用。

EIAS 使用 /1/column_chromatography_prediction，IDT 使用 /fw2604697tvh/column_chromatography_prediction。现有 EIT SSH 密钥与原主机指纹通过严格校验。两处物理卡分别为 A100 PCIe 两张、A800 PCIe 两张。IDT 缺少 LMABO 真实分叉。EIAS 两张物理卡均无对应的 Task D 五 seed 资格文件。实际执行见[研究报告](REPORT.md)。

## 回收并重算的既有实验

[结果清单](tables/archive_inventory.csv) · [逐 seed](tables/v5_paired.csv) · [删除一个 seed](tables/v5_delete_one.csv) · [原逐轮发布](evidence/v5/) · [核验代码](inventory.py)

| 实验 | 范围 | 主拟合 | 各臂 normalized AULC 均值，越低越好 |
|---|---|---:|---|
| Residual | 333–1005 | 420/420 | R0 0.441944，R1 0.444659，R2 0.446265，R3 0.450791 |
| Hybrid | 333–1005 | 315/315 | K3 0.441198，K5 0.443148，K10 0.446828 |
| Ensemble-IVR 早期 | 333–525 | 90/90 | K3 0.645185，K5 0.650729，K10 0.603599 |
| Ensemble-IVR 中期 | Random 813–909 | 45/45 | K3 0.516218，K5 0.514956，K10 0.499790 |
| Chemical–Latent Core-set | 333–1005 | 210/210 | α=.50 为 0.469830，α=.75 为 0.460264 |
| Facility | 333–525 | 60/60 | α=.75 为 0.631333，纯 latent 为 0.628784 |

共 85 条完整方法与 seed 组合、1140 个历史主拟合。正式发布范围以各自实验合同为准。EIAS metrics/final 各完成标志已核对。Ensemble 和 Fusion 对照原 manifest，后者与 Ensemble 中期也核对 IDT 发布的逐轮文件和 manifest 摘要。Residual 核对合并回执、原表摘要及 IDT 12203 分片。Hybrid 逐一比对两个生产目录共 330 个拟合回执摘要。每个窗口从实际预算重算梯形面积。这里校验的是发布链及指标，没有对全部 V5 权重逐个重训或重算预测。旧 V3 Hybrid 的辅助成员设备不同，不能替代新 K3。两个 Ensemble 窗口起点不同，不能相连。Core-set 的两种混合权重比较不能回答是否胜过纯 latent 的问题。

## 未完成和不能复用的结果

[逐轮进度](tables/agent_rounds.csv) · [原始轨迹回执检查](archive_audit.py) · [跨服务器摘要](evidence/v5/idt_agents.txt)

| 方法 | 157 | 887 | 2357 | 6101 | 12203 | 新增拟合历史数 | 余下未封存 |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1 | 0 | 0 | 3 | 1 | 3 | 7/50 | 43 |
| H1 | 3 | 3 | 3 | 0 | 3 | 12/50 | 38 |
| A1 adaptive agent | 0 | 1 | 2 | 0 | 2 | 5/50 | 45 |

两台入口均未发现相应在跑进程，两侧进度完全相符。0 表示只有 L333，未见任何增量拟合。缺少的后续节点按未完成处理。没有把预览、排队、空目录或单有请求的节点计入训练。这里的 A1 agent 与阶段切换研究中的 A1 Scientific 续跑命名不同。以上实验本轮新增训练均为零。

## 研究对照

逐项比对 N、S、S6N 共 165 个节点与正式 five_seed_with_supplemental_2357 数据，权重摘要完全一致。N 在 L429 由 Task D A 和 V3 gradient_ivr32 的同一 checkpoint、开发行、有序 L/U 接合。S 的首三轮来自 Task D B，其后是 Scientific 正式续跑。2357 采用 a_recovery_2357，原拒绝记录仍在。S6N 从同一状态分支。所有 S3N 在 L493 都有独立的 checkpoint 与选择历史，L333–429 前缀与 S 相同，L461 起各自推进。运行前未发现任何合格的 L525–653 续跑回执。另见[短窗审计](switch_protocol.md)。历史 PureLLM、Numerical-first、H2、N-origin 后接 Sol 的选择不能替代 P0。L333 的旧 D 经完全复现后直接复用。

[额外查重脚本](find_prior.py) 按已封存决策计算 10 个 D 目标有序 L 摘要，并加入当时已产生的 157 五个 S3N 续跑节点。有序 L 不一致即可排除复用，命中后仍需核对 U、checkpoint、训练合同。对两个 GPFS 已有研究的正式 fit_receipt.json 进行检索，跳过发布代码、模型和梯度缓存等目录。本次所查六个预算共核对 EIAS 742 份、IDT 740 份，无命中、无解析错误。同一档案在两边出现不计算作独立重复。见 [查重目标](evidence/targets.json)、[EIAS](evidence/prior_e.json)、[IDT](evidence/prior_i.json)。
