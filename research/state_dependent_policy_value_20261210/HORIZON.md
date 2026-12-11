# L525 分叉的单轮与长期收益

两个队列均有五个 seed 的真实同起点后缀。Historical 共运行九批至 L813，Scientific 共运行四批至 L653。比较量为 **Current-U IVR 的开发误差减继续臂的开发误差**，负值支持 IVR。继续臂在 Historical 是按原顺序回放的 A7/M2 批次并同卡重训，包含原归档的外部干预。在 Scientific 是实时生成的科学 PureLLM 继续。下文按来源分别报告。

## 共同状态复核

- **Historical。** 从 Git 归档核对五份实际 L525 checkpoint 文件的 SHA-256，从冻结 split 和六批已接受的有序 B32 重建五组 L525/U525。五个历史继续、五个切换 IVR 和五个切换 Random 的起点与各 seed 的归档权重一致。L525→557 的 15 个原始选择均通过选样、揭示和重训回执核对。历史继续的五个 B32 也与 Git 归档的接受顺序一致，Random 的五个 B32 与按原 PCG64 派生 seed 重建的顺序一致。同一 A100 物理卡完成 180/180 次后缀拟合，含另一起点的五条自有 IVR 轨迹。五个历史权重的当前卡开发 NRMSE 复核差最大为 5.66×10⁻⁸，桥接拟合为零。 [原合同](../llm_numerical_overnight_20261205/TASK_B_STAGEWISE_CONTRACT.md) · [设备与资格记录](../llm_numerical_overnight_20261205/TASK_B_RUN.md) · [正式终态回执](../llm_numerical_overnight_20261205/results/task_b/L813_execution_receipt.json)
- **Scientific。** 五份 L525 handoff 的权重文件和 tensor 摘要与两臂原拟合回执匹配。十个 L525→557 B32 的出站选择、揭示权限、选前及选后有序 L/U 和开发评价经原始回执和数组核对。程序复核了训练与执行合同 SHA-256、开发支持索引 SHA-256、端点尺度和同卡回执。原运行的 4/5 封存状态及 seed 2357 首次 L493 科学校验拒绝保留在档案中。本表使用 2357 正式独立补跑中生成的 L525 handoff，纳入两臂真实 L653 终点。合计 35 次 A1、20 次 A2 新拟合。 [原合同](../llm_numerical_revision_stagewise_20261206/A_RUN_CONTRACT.md) · [4/5 回执](../llm_numerical_revision_stagewise_20261206/results/a/final_L653/a_execution_receipt.json) · [补跑回执](../llm_numerical_revision_stagewise_20261206/results/a/recovery_2357_L653/a_execution_receipt.json)
- **评价与来源。** 每个 seed 用冻结的 416 行开发支持与 L333 端点尺度。所有纳入节点的 Combined NRMSE 均从公开的 V1/V2 RMSE 与归档尺度复算。两来源五组起始 checkpoint 和有序 L/U 摘要各自不同。早先独立读取数组的四个 seed 中，两来源新增 192 行只共享 92–113 行。当前比较各用实际同源起点，后缀策略随各臂自己选到的样本演变。涉及后续预算的同预算指标配对都以相同 L525 祖先为单位。 [共同状态核对](horizon_state_receipts.csv) · [L557 逐臂和批次证据](horizon_l557_menu.csv) · [原配对顺序审计](../llm_numerical_revision_stagewise_20261206/mechanism/l525_state_overlap.json)

通过 EIAS 42055 只读回收 GPFS 的原始回执和有序索引。压缩包含两轮的 300 个元数据文件和数组，覆盖上述 25 臂及另五个 IVR 自有后缀对照。SHA-256 为 `96a406f451ee9b818b219f02e019f940a47234e4809781feac7375d04d6f10ea`。复算直接校验压缩包及内部回执散列。 [元数据归档](horizon_archive/receipts.tar.gz)

## 两个固定后缀的收益

表中为五 seed 等权均值，括号是 IVR 获胜数。局部 AULC 按原合同以真实 B32 节点作梯形积分，并除以起止预算差。L525 指标两臂相同，因此 L525–557 局部 AULC 差等于 L557 终点差的一半。

| 起点来源 | 终点 | 终点 ΔNRMSE | 局部 ΔAULC | 首轮赢家与终点同向 | 首轮赢家与 AULC 同向 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical | L557 | −0.006511（3/5） | −0.003255（3/5） | 5/5 | 5/5 |
| Historical | L653 | −0.023200（3/5） | −0.010146（3/5） | 3/5 | 3/5 |
| Historical | L813 | −0.018793（4/5） | −0.014324（4/5） | 4/5 | 4/5 |
| Scientific | L557 | −0.008207（4/5） | −0.004103（4/5） | 5/5 | 5/5 |
| Scientific | L653 | −0.007920（3/5） | −0.008850（3/5） | 2/5 | 4/5 |
| Scientific | L813 | 缺原实验节点 | 缺原实验节点 | — | — |

Historical 还保存 Random 同起点后缀，逐 seed 比较见 CSV。至 L813，Random 终点和局部 AULC 相对历史继续平均恶化 0.07026、0.03543，均为 0/5 改善。Scientific L653 的 IVR 终点优势对 seed 12203 敏感，去掉该 seed 后均差为 **+0.002223**。Scientific L653 的局部 AULC 与 Historical L813 的终点、局部 AULC 在逐一删掉任一 seed 后仍保留均值方向。Historical L813 的 2357 终点恶化 **4.57%**，超过既有合同 3% 的单 seed 护栏。 [均值、中位数与留一敏感性](horizon_summary.csv) · [原 Historical 门槛裁决](../llm_numerical_overnight_20261205/results/task_b/L813/decision.json)

![两个来源的逐 seed IVR 相对继续臂开发 NRMSE 差](horizon_ivrswitch_delta.png)

### 赢家反转的幅度

下表列出任一后续读数与首轮异号的配对。IVR 领先对应负值。

| 来源 | Seed | L557 ΔNRMSE | 后续终点 | 终点 ΔNRMSE | 局部 ΔAULC | 相对首轮变更的赢家 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Historical | 157 | +0.001861 | L653 | −0.029135 | −0.024877 | 终点、AULC 转为 IVR |
| Historical | 157 | +0.001861 | L813 | −0.069918 | −0.035054 | 终点、AULC 转为 IVR |
| Historical | 6101 | −0.000769 | L653 | −0.046608 | +0.000571 | AULC 转为历史继续 |
| Historical | 12203 | −0.026434 | L653 | +0.003283 | −0.007281 | 终点转为历史继续 |
| Scientific | 157 | −0.000389 | L653 | +0.023052 | +0.007513 | 终点、AULC 转为 Scientific |
| Scientific | 887 | +0.041793 | L653 | −0.007311 | +0.022478 | 终点转为 IVR |
| Scientific | 2357 | −0.030604 | L653 | +0.020175 | −0.008947 | 终点转为 Scientific |

Scientific 157 和 Historical 6101 的首轮优势均小于 0.001。Scientific 887 和 2357 的首轮绝对差均超过 0.030，后来仍出现终点反转。符号计数保留所有配对，幅度读数用于判断这些反转的大小。 [含未反转 seed 的全表](horizon_paired.csv)

### 最近一轮反馈的限度

作一个可复算的事后诊断。即使给决策者两个反事实的 **L557 开发 NRMSE**，并承诺沿首轮赢家的原分支走到底，平均终点 regret 在 Scientific L653 仍为 **0.010108**，在 Historical L653/L813 为 **0.006484/0.013984**。三者均高于各自始终用 IVR 后缀的 **0.008645/0.002947/0.003078**。regret 的参照是每个 seed 两条已运行固定后缀中该读数更低的那条。Scientific 若把读数换为局部 AULC，首轮赢家的 regret 为 **0.001503**，低于始终 IVR 的 **0.005998**。后续读数的选择直接改变首轮信号的价值。

实际部署仅有选中分支的上一批 prequential residual 等已揭示观测，缺少逐状态两臂开发误差。两条后缀从 L557 起各有自己的 checkpoint、L/U 和历史，以上首轮赢家诊断只评价原固定后缀的可预测性。近期误差同时反映已选行的难度和覆盖，若要据此切换，需验证其对同一真实当前状态下反事实策略差的增量解释力。不同后缀的逐预算赢家不能拼成已有闭环。 [首轮赢家 regret 与替代固定策略](horizon_summary.csv)

## IVR 自有状态的反向分叉

五个自有 IVR L525 状态有 V3/V4 来源与后续 Current-U 记录。已从 GPFS 独立复核这五个实际 L557 拟合及完整 B32，Task B 设备上的 B32 顺序与原 V4 归档一致。在已核验的归档中，仍缺少从这些实际状态切换到 **Scientific PureLLM** 的同起点封存选样和重训。12 月 9 日的状态转接代码通过本地 mock，原报告明确反向实时调用及重训为 `NOT_RUN`。L429 的反向计划和 P1/H1/H2/A1 的其他轨迹各有自己的起点和协议。平台可访问性与查验范围见项目状态审计。 [五个 IVR 自有续跑对照](horizon_reverse_ivr_controls.csv) · [IVR 起点档案](../llm_numerical_overnight_20261205/stagewise_anchor_evidence.json) · [反向转接资格](../lmabo_adaptive_acquisition_20261209/SCIENTIFIC_STATE_TRANSITIONS.md) · [项目状态审计](PROJECT_STATUS.md)

北京时间 12 月 11 日 00:29:52 查验 GPFS 的 `lmabo_adaptive_acquisition_20261209/phase0b_20261211`，该目录只见 `release_v1`、`release_v2`，在核查范围内未见封存选样、状态或训练结局。新增预检核对 L429 A/B 源工件，续跑设备资格记为 `NOT_ADMITTED_BY_THIS_AUDIT`。新增短窗入口对应的是 Scientific L429 切换到 Current-U IVR。 [L429 预检](../lmabo_adaptive_acquisition_20261209/gpfs_admission_20261211.json) · [短窗入口](../lmabo_adaptive_acquisition_20261209/numerical_short_window.py)

最低有判别力的后续对照是只做 **L525→557**。五个 IVR-origin seed 分别冻结真实 checkpoint、初始化、RNG、有序 L/U、已揭示历史、开发支持与尺度，将 Current-U 的已存 B32 和科学转接生成的完整 B32 各提交一次真实拟合。已有 IVR 对照能逐项核对同协议、同卡或已资格设备及批次散列时，增量是五个科学提议与五次主拟合。必要时增加五次 IVR 配对重训。首次进入 Scientific 时冻结空假设库和基于已揭示日志的可追溯 prequential 反馈。并列报告逐 seed 差、失败分母和已有 Scientific-origin 配对。跨来源的策略差变化在此设计上仍含策略原生记忆与验收协议的共同影响。若结论要求单独识别模型与候选池状态的作用，需要额外在 Scientific-origin 一侧采用相同的记忆入口。用首轮结果检验来源交互是否大于可核对的训练波动，再考虑是否推进同源四轮窗口。

## 本轮增量与复现

历史分叉、原终点、原局部 AULC、历史护栏以及 Scientific 2357 的反转均已报告。本轮从原始研究导出独立复算，新增跨读数的逐 seed 首轮赢家一致性、承诺沿已有固定后缀的 regret 及其固定 IVR 参照、两来源留一敏感性和逐臂工件资格表。补齐 25/25 首轮原始批次与真实结局的完整绑定。源文件仅用于派生开发结果、无标签 split、归档选择 ID、回执和 checkpoint 文件摘要。 [先前分叉与 AULC](../model_misspecification_scientific_al_20261207/phase3_state_dependence/BIDIRECTIONAL_BRANCH_RESULTS.md) · [先前局部 Oracle](../lmabo_adaptive_acquisition_20261209/PHASE0_EXISTING_EVIDENCE.md)

在仓库根使用已有 NumPy 和 Matplotlib 环境。

```sh
python research/state_dependent_policy_value_20261210/analyze_horizon.py
```

[逐预算节点](horizon_nodes.csv) · [配对复算代码](analyze_horizon.py)
