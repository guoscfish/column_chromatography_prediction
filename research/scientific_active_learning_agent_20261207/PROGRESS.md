# 运行进度

## 2026-12-08 22:12 封存快照

N0 和 H2 各完成 50/50 轮，五个 seed 均到 L653。P1、H1、A1 分别封存 7/50、12/50、5/50，最远分别到 L429、L429、L397。训练感知选点另完成八次独立重训。L333 和历史 L525 对照的平均 NRMSE 差均为正，N1 保持 Hold。 [逐轮封存](results/42030_paid_trajectories_verified.json) · [学习曲线](figures/paid_short_window_learning_curves.png) · [数值复验](results/track_a_candidate_confirmation_42030/summary.json)

21:51 的计费快照已核对 66 笔 API 调用，实扣 62.066106 网关单位，当时预付余额为 15.120532 单位。P1 seed 12203 的第三轮规划以原始请求字节恢复，通过提交校验后完成了下一次真实重训。 [扣费快照](results/provider_usage_42030_66_calls.json)

23:32 已核对 69 笔，实扣 64.864694，预付余额 12.321944。客户端合盖休眠跨过 A1 seed 12203 第三轮规划的响应窗口。原请求超时后经供应商同源查询确认无法取回答卷，保留扣费并隔离该轮。42030 上其他符合条件的轨迹从封存回执续跑。 [69 笔对账](results/provider_usage_42030_69_calls.json)

## 初始阶段记录

| 工作 | 实际完成 | 当前结论 |
|---|---|---|
| Track A 机制 | 6/6 机制拟合，另 1/1 工程重放 | 四次同源 B32 重放中的三次线性预测输给零更新；两个同 L 控制均出现核漂移。 |
| Track A 数值筛查 | 2/2 全池候选真实拟合 | Training-aware 原始 NRMSE 差为 L333 起源 +0.04828、L525 起源 −0.03935。正式 N1 暂缓。 |
| Track B P1 | 5/5 P1 起点真实封包，25/25 匹配反馈机制输入 | 不计作收到真实答卷或完成 QGeoGNN 重训。 |
| Track C H1/H2 | 五次 H2 合规旧档回放，EIT 同期 H2 首轮 5/5 已封存，H1 起点包 5/5 | 旧档回放模型散列与本期正式 L333 不同。 |
| Track D A1 | 五个冻结档案真实工具烟测及 EIT 同期首轮起点包 5/5 | 付费真实答卷与重训仍待授权。 |
| 相同训练合同复核 | Task D L365 五 seed 5/5 跨设备训练通过 | 平均开发 NRMSE 差为 0。 |
| API 使用 | 0 付费请求 | 自动审批拦截首个外送 P1 状态包。费率与额度已只读核实，等待对 Tremend 的实际外送授权。 |

首轮 [H2 开发结果](results/h2_l365_development.csv) 与 [15 份请求绑定散列](results/l333_staged_request_hashes.json) 已保存。N0 首轮 seed 157 已封存，实际 1/5，H2/N0 正式十轮在 EIT 单卡队列。首个同期配对的 L365 NRMSE 为 H2 0.747400、N0 0.718885，差为 +0.028514。

六份机制复核存于 [Track A](track_a_numerical/LINEARIZATION_PILOT_RESULTS.md)。[跨设备资格](results/task_d_hardware_parity.json) · [机制输入清单](results/feedback_l397_manifest.json) · [科学判断](FINAL_DECISION.md)

[A1 真实归档工具烟测](results/a1_archived_tool_smoke.json)。

## 2026-12-08 恢复后的已核验进度

- H2 五个 seed 走完 50/50 次拟合，L653 平均开发 NRMSE 0.551400，平均 AULC 0.650776。前三个完整的同期 N0 配对中，H2 的 AULC 和 L653 NRMSE 均落后。 [现有配对与曲线](track_c_quantitative_feedback/DETERMINISTIC_FEEDBACK_BASELINE.md)
- 上一批 N0 在截止时间留下 31/50 个节点。从原卡恢复 seed 2357 至 L653，2026-12-08 10:20 北京时间核验有 34/50 轮、3/5 个完整 seed。seed 6101 和 12203 已到 L397，剩余 16 轮由 EIT 串行续跑。队列按每个种子和每轮检查 fit 回执。
- P1 seed 157 的首笔实际请求返回 Astra xhigh，估计费用 0.9019456，保守记账 1.9163976。答卷在初始状态的反馈字段不合规，宿主已准备范围限定的格式修复。自动审批要求扩展实际外送的授权，修复和后续请求暂停。 [首笔回执摘要](results/p1_first_paid_call_summary.json)

## 迁移至 EIT 42030

42030 挂载同一份 GPFS。旧 42023 在当前轮封存后暂停。新实例两张 A100 的 Task D L365 五种子复核均通过，开发 NRMSE 差值均为零。GPU 0 负责 P1、H1、A1，GPU 1 接续 N0。已在 GPU 1 封存新节点。两张卡各有 UUID 独立的资格与重训回执。

迁移确认时 H2 已完成 50/50 次重训。11:07 北京时间，N0 已完成 40/50 次，三个 seed 到 L653，两个到 L493。付费账本保留原三阶段请求。P1 seed 157 的规划修复已通过，B32 答卷在 SSE 创建后超时。该轮被隔离并继续保留 4.844288 网关单位预留。H1 seed 157 已在新 GPU 0 校验 B32、揭示 32 行并完成重训。A1 已在新卡执行真实规划选择的数值工具。累计 45 次物理调用和 72 网关单位上限继续由同一账本执行。

[迁移与完成分母](results/migration_42030/migration_receipt.json) · [GPU 0 资格](results/migration_42030/gpu0_hardware_parity.json) · [GPU 1 资格](results/migration_42030/gpu1_hardware_parity.json) · [H2 完整窗口机制](reports/H2_L653_MECHANISM.md)

## 首个完整同期比较

42030 的 GPU 1 于北京时间 12:09 封存最后一个 N0 节点。N0 和 H2 各有五个完整 L653 轨迹，各 50 次有效重训。两方法共享每个 seed 的 L333 checkpoint。H2−N0 平均 AULC 为 +0.124655，L653 开发 NRMSE 为 +0.141695，五个配对方向一致。随后 GPU 1 以冻结 H2 seed 157 的 L397、L525 执行严格对完成乘子与预序误差乘子的 2×2 消融。 [完整结果](results/n0_h2_l653_42030/summary.json) · [消融合同](reports/H2_MATCHED_ABLATION.md)

H1 的 157、887 首个 B32 均已在 GPU 0 封存到 L365，开发 NRMSE 分别为 0.771239 和 0.635839。P1 seed 887 的规划修复仍未生成合规的初始反馈字段。A1 seed 157 的最终答卷先以错误推理规格返回，后续正向路线核验通过。该最终请求的一次精确重放已获得 Astra/xhigh 创建事件，但再次超时。原最终答卷和重放费用均保留，尚无合规 A1 refit。 [L653 快照及尚未完整的臂](results/n0_h2_l653_42030/per_round.csv)

GPU 1 完成两起点全部 8 次 H2 消融重训。seed 157 的两个原 H2 重放开发指标完全复现。在四个条件配对中，关闭严格对乘子使单步 NRMSE 下降 0.0351–0.1707。四个其余 seed 的复验代码通过测试。 [消融结果](reports/H2_MATCHED_ABLATION.md)

A1 seed 887 的初次规划触发了实际覆盖工具，暴露了角色别名映射错误。修正后复用原规划及请求，覆盖工具通过并生成后续请求。最终请求返回合规 Astra/xhigh 答卷，已回传 EIT。其重训回执尚待核验。新建 SSH 连接在密钥交换前被重置，协调器停止启动新请求。13:36 的只读账户核对确认 15 笔累计实扣 15.448936，剩余 61.737702 网关单位。 [逐笔核对](results/provider_usage_42030_15_calls.json)

## 15:42 恢复后的封存核验

42030 GPU 0 上的 A1 seed 887 首轮已经封存。模型规划触发两次物理响应分析及一次覆盖分析，随后合规答卷选出 32 个唯一候选，揭示 B32 和成功重训。L365 开发 NRMSE 为 0.522605。同源 H1、H2 和 N0 分别为 0.635839、0.635343 和 0.522391。该配对只覆盖一轮一个 seed。 [A1 首轮实际回执](results/a1_first_live_b32_42030.json)

Mac 重启清理了临时付费账本。42030 留存的 14 份答卷副本与重启前核验散列全部一致，未同步的 A1 157 超时重放仅有已核实扣费和答卷散列。累计 15 笔物理调用、原两处隔离和实际扣费继续作为续跑的开账证据。 [旧账逐笔核对](results/provider_usage_42030_15_calls.json)

恢复后，P1、H1、A1 均封存了至少一个完整的 L397 窗口。seed 2357 和 12203 各有三条方法轨迹形成可用的两轮对照。H1 seed 157、887 后续封存到 L429。P1-6101 的一次供应商终止事件缺少模型和推理身份，经过原注册的 P1-12203 独立规划返回合规 Astra/xhigh 后恢复队列，原轮保留费用并隔离。截至 59 笔已对账调用，累计实扣 55.604408，原账户余额 21.582230 网关单位。 [逐轮封存快照](results/42030_paid_trajectories_verified.json) · [供应商身份事件](results/provider_route_event_49_42030.json)
