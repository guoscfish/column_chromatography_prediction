# 仓库、运行平台与依赖审计

12 月 11 日已补核最新研究提交、Task D 的 GPFS 工件、GPU 桥接和 Sol/max 路由。本文以下内容保留 12 月 9 日的审计基线。 [12 月 11 日续跑记录](RUN_20261211.md) · [GPFS 工件核验](GPFS_ADMISSION.md)

核对日期为 2026-12-09（北京时间）。GitHub SSH 的 `git ls-remote --heads origin` 只读查询确认下列 SHA。用户给出的 SHA 与远端 main 相同。

| 引用 | 核对结果 |
|---|---|
| 初始本地 HEAD、远端 main | `5f2d3f86ec2e7ed14a599294aad244858d3906d5` |
| 最新研究分支 `codex/scientific-active-learning-20261207` | `2bc65709ea8817ac91014da3365193ab5769b7ca` |
| 研究分支相对 main | 六个后续提交，新增 1,524 个文件。Task D、阶段切换、V4 及其 `src/`、`scripts/` 入口无差异 |
| 原工作区已有内容 | 五个未跟踪研究目录。新研究放在独立目录，保留现有分支、未跟踪文件和历史归档 |

用最新研究分支的已提交内容核实模型错设、V5、后续科学协议与跨卡资格。它比基准增加 `a0a8fbf2f`（科学 AL）、`ae173ff07`（独立复验）、`e2fbe3a66`（训练感知对照）、`6801d0922`（V5 研究归档）、`0217a1c4c`（数值 V5）和 `2bc65709e`（V5 配对诊断及 bank 缓存资格）。基准已有冻结协议仍为本研究执行依赖。科学 Agent P1/H1 和 V5 的新方法留作诊断。V5 的精确重训/梯度资格绑定被复核的模型、支持集和物理卡，尚无 Task D L429 的桥接回执。

初始未跟踪目录为 `research/model_misspecification_scientific_al_20261207/`、`research/numerical_al_v5_training_dynamics_20261208/`、`research/purellm_followup_20261205/`、`research/scientific_active_learning_agent_20261207/`、`studies/active_learning/numerical_al_v5_comprehensive_20261209/`。发表用研究工作区处于干净状态。对已有研究分支和本地工作区均未执行切换、提交、合并或改写。

## 平台核对

| 入口 | 本轮只读结果 |
|---|---|
| 原 Task D 入口 42098 | SSH banner 超时。最后合同确认的设备与当前可分配状态分开记录 |
| 配置的 `eit-hpc` | 连接解析经过配置的中转，SSH 报告中转主机身份与已知密钥不符 |
| V5 入口 42058、42111 | 严格校验缺少可信 ED25519 主机密钥。两张卡的归档 UUID 均区别于原 Task D |
| GPFS | macOS 无本地挂载，本轮未建立经验证的远端 SSH 会话。运行工件字节、锁、租期和运行时现状待实时核验 |
| Mac 网关 | 归档可核对历史 Astra/xhigh、`key_01` 和 Responses SSE；历史私密运行目录不可用。本轮授权为 0，实时身份、逻辑槽和 SSE 合同待核对 |

原 Task D GPU 为 `GPU-a610f2f9-1387-88fd-7e51-e701958157aa`，NVIDIA A100-SXM4-80GB，原驱动 595.91.07。冻结包版本为 Torch 2.10.0+cu128、Torch Geometric 2.7.0、NumPy 2.4.6、pandas 3.0.5、SciPy 1.17.1、scikit-learn 1.9.0、RDKit 2025.9.3。运行合同需要原 Task D 物理锁、同训练 RNG、同初始化、相同冻结 416 行开发支持与尺度。外部检查继续使用可信主机密钥。当前研究不具备 live 资格。 [Task D 合同](../llm_numerical_overnight_20261205/TASK_D.md) · [阶段运行合同](../llm_numerical_revision_stagewise_20261206/RUN_CONTRACT.md) · [V5 台账](../../studies/active_learning/numerical_al_v5_comprehensive_20261209/COMPUTE_LEDGER.json)

源码和关键输入摘要见 [SOURCE_SHA256SUMS](SOURCE_SHA256SUMS)。本地回归环境为仓库现有的 Conda `fish`，Python 3.11.14。
