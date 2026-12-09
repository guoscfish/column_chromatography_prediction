# B · 委员会规模、真实预测收益和计算代价

## 已核验的共同状态证据

V2 的五个 L333 Random 公共状态分别训练了真实 K10，固定索引 0–9 的前缀形成 K3、K5 和 K10。脚本核对原运行回执的七份表及逐表 SHA-256，并从公开候选 QBC 分数及 canonical 池顺序单独重建 15/15 个归档 top-B。L525、L813、L1005 的历史冻结结果只有 K3。L813 共用的是从 Random 自有状态分出的已归档 Hybrid K3 成员。统计表保留当前 U 的代理与早停 416 行在开发模式的诊断。开发标签曾用于 checkpoint selection，所测覆盖和相关属于探索证据。 [V2 真实成员](../numerical_al_v2_20261127/NESTED_A100_DIAGNOSTICS.md) · [复算与校验](results/archive_ensemble_fusion/receipt.json) · [顺序复放](results/archive_ensemble_fusion/nested_qbc_replay.csv)

| K | 数值秩 / 有效秩 | QBC 重采样排序稳定性 | V1/V2 方差–绝对误差 Spearman | 名义 80% 实际覆盖 V1/V2 | IVR 代理减量 | 平均辅助训练秒/状态 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 2 / 1.939 | 0.836 | 0.446 / 0.442 | 94.3% / 95.0% | 96.6% | 67.4 |
| 5 | 4 / 3.808 | 0.905 | 0.488 / 0.497 | 94.4% / 95.2% | 91.2% | 141.2 |
| 10 | 9 / 8.058 | 0.943 | 0.514 / 0.533 | 94.5% / 95.1% | 77.4% | 356.2 |

表中每个 seed 等权，适用同一 L333，但按 K 使用各自风险分母。K 越大，协方差秩与 QBC 稳定性越高，边际方差也更能排列部分早停误差；成员 0 加单位噪声的 Gaussian 解释仍然过覆盖，联合跨行条件化可靠性没有从涨秩自动获得。K10 比 K3 辅助训练约 5.3 倍。较低的代理减量比例符合较高秩目标的剩余方向更多，不能说明它的真实收益更低。归档规模诊断从成员 0 的固定均值出发，故可区分协方差效果与更换为委员会平均预测带来的预测器效果。 [逐 K 数值](results/archive_ensemble_fusion/ensemble_scale.csv) · [秩、校准与覆盖图](results/archive_ensemble_fusion/committee_fusion_archive.png)

## 生产合同和独立检查

各成员保留 V2 的成员初始化种子、训练 RNG、完整损失与固定早停设置。B2 直接调用 V2 的 `hybrid_top25_v2`。K3 走历史函数，K5/K10 改变的是 q50 总体标准差所用的成员，仍除以 L333 两端点尺度，使用稳定池序的 Top25% 以及 member 0 当前 128 维 latent 的 farthest-first。B3 对标准化双输出用固定前缀重新中心化，令 \(F_k=(Y_k-\bar Y)/\sqrt{K-1}\)。风险使用当前 U 不变的均匀参考、两个端点各 0.5、单位观测工作协方差，并在每选一行时更新双输出条件后验。中心化后秩至多 \(K-1\)。K3 的排序与分数逐元素回归，K3/K5/K10 的每一步另用直接逆解枚举检验。V5 两种方法的正式评估继承同一 member 0 输出。委员会辅助成员未参与正式预测均值或开发选点。 [选择和缓存](ensemble.py) · [连续队列](run_ensemble_fusion.py) · [测试](test_ensemble_fusion.py)

历史 V3 的 Hybrid K3 已完整封存五 seed L333–1005，还延续至 L1485。本轮将已封存的 EIT K10 截为 K3，使用同一 member 0、相同 L/U 与端点尺度重放五个 L333。与 V2 Stage A 的旧 Hybrid K3 比较，五组有序 B32 均不相同，交集依 seed 顺序为 27、30、29、30、25 行。旧 V2 Stage A 首轮明确复用了 RTX3090 的成员 1/2。新旧成员初始化相符，但归档及本轮的成员权重均不一致。故历史 K3 只作描述性对照。当前正式 K3 需要在同设备重跑，初始状态直接读取 K10 已训练的前三名成员。新分支之间只在有序 L/U、验证、member 0 源 checkpoint、训练设置及同一物理设备完全一致时共享成员。辅助 GPU 节点不使用开发真值进行采集；开发特征推理单独留存用于离线资格。缓存路径与训练成员回执可以恢复，跨分叉的有序集合和源权重变化会阻止错误复用。 [V3 完整轨迹](../numerical_al_v3_long_horizon_20261129/reports/sealed_L1485/RESULTS.md) · [本轮 K3 前缀重放](results/archive_ensemble_fusion/new_K3_prefix_control.json) · [复算入口](verify_hybrid_k3_control.py)

## 实际效能分母和待办

原 V2 同卡 K3 Ensemble-IVR 至 L429 已完成 5/5，对 Hybrid 平均 AULC +0.01417，终点 NRMSE +0.04454。原 V2 留下的 L813–909 同卡新分叉未运行 Ensemble-IVR。该比较并未控制秩变量，因此只支持“该 K3 IVR 版本当时未胜 Hybrid”。V5 的 K5/K10 Hybrid、K3/K5/K10 原点 L333–525 及 Random L813–909 的 Ensemble-IVR 均需独立读取本轮训练回执。当前报告的历史与 CPU 审计分母不以零填补任何 V5 连续轨迹。 [V2 同卡 Stage A](../numerical_al_v2_20261127/receipts/a100_stage_a/full/method_summary.csv) · [V2 阶段范围](../numerical_al_v2_20261127/NEXT_STAGE_DECISION.md)

| 连续运行 | 未扣复用的新增主拟合 | 未扣复用的辅助拟合 |
| --- | ---: | ---: |
| Hybrid K5、K10，新起点至 L1005 | 210 | 1,365 |
| 匹配设备 Hybrid K3 新对照，至 L1005 | 105 | 210，含已共享的 L333 前缀 |
| B3 早期三枚举，至 L525 | 90 | 450 |
| B3 Random L813 三枚举，至 L909 | 45 | 225 |

Hybrid 两臂在五个共同 L333 状态中可共用 K5 的 20 个辅助训练，完全重复的后续有序状态可继续复用。按原 V2 L333 实测时长，新 K5 与 K10 不共享的辅助 GPU 墙钟约 14.5 小时，加上各自的主模型和 I/O。若早段 K3 路线能完整证明与本轮同设备同选择，可复用原五 seed L429 的 15 次主拟合，但仍需完整获得 L525 终点，跨设备未通过时必须保留匹配对照。中期锚取 Random 自有 L813，不能直接以自有 Hybrid 或 IVR L813 作为共同来源。运行入口的硬件资格、缓存和端点条件不以短窗排名中断应继续的 B2 轨迹。 [命令入口](run_ensemble_fusion.py)
