# PureLLM 新旧协议与数值增量价值审计

基线为 `codex/numerical-al-v4-20261203` 的 `61a5da334eeebca4c5e112c3b06321f558894a6c`，用 GitHub 只读查询核实远端分支同一提交。旧五 seed 完整实验来源为 `1dbbdee0a732fad48156d957805c6b8a115bc575`。主窗口为 L333–493，seed 为 157、887、2357、6101、12203。纵向比较各用 25 个实际接受并重训的 B32。只读使用冻结输入、已授权反馈及开发指标。新增 GPU 拟合、付费 LLM 调用、封存测试标签读取均为零。

## 结论

**最早可定位的退化发生在选点。** L493 开发 nRMSE 由旧版 0.48928 升至新版 0.65250，AULC 由 0.59915 升至 0.69035，五个 seed 方向一致。新版取得旧版 35.2% 的窗口内误差降幅。96% 是 24/25 个新首答满足新版接受条件。旧版最初主答有 19/25 直接通过，容器首判为 24/25，其中含续跑和恢复后的记录。新版简化回复结构，逐点证据、反馈解释和假设更新都可以省略。它改善了可执行性，同时降低了对逐点科学论证的要求。 [配对曲线与实际批次](longitudinal_report.md) · [协议审计](protocol_report.md)

**L333 的同状态证据显示了决策转移的方向。** 新版的平均新分子数由 18.8 升到 21.0，化学平均距离降幅仅从 17.55% 降到 16.66%，化学最大距离改善反而增加。与此同时，Gradient-IVR singleton 分位由 81.26% 降到 59.02%，固定潜空间 FL 目标增益从 35.39 降到 18.95，V2 q50 的上十分位选点从 17.2 降到 9.2 个。完整 B32 风险减量在 CPU 重放中从初始风险的 53.46% 降到 40.61%，五个 seed 均下降。历史 CUDA 原始 Jacobian 字节未取得，CPU 重放的精确批次运算使用相同 checkpoint、L/U、尺度与归档 B32，并用封存的 CUDA singleton 和历史批风险验证数值接近度。 [L333 统一指标和误差来源](l333_same_state.md)

**零假设更新产生在模型回复。** 新版 26 条原始回复均省略假设更新与反馈解释字段，25 个接受批次均无后续版本。Prompt 与 schema 保留可选的假设通路。两版后四轮各 20 份主请求均带入紧邻前批 32 条已授权反馈，数值逐条一致。旧版有 31 个更新、259 个选点明确引用前批，新版为 0 个更新、12 个引用。按物理条件审计，新版仍实际回访高残差锚，71/153 个拥有可用对照的高残差锚形成下一批严格匹配，旧版为 64/160。证据支持新版丢失了可逐点核验、可通过假设状态累积的论证链。 [假设与反馈审计](protocol_memory_report.md) · [反馈锚机会核验](longitudinal_feedback_anchors.csv)

**硬件与历史干预是独立的竞争解释。** 五个 L333 checkpoint 和起点有序 L/U 绑定一致，25 对初始化参数哈希、seed 与验证 ID 哈希一致。旧拟合使用 RTX 3090，新拟合使用 A100-SXM4。在 V4 已完成的旧批 A100 复拟中，旧 L365 均值从 0.66357 变为 0.65039，仍优于新版的 0.69178，4/5 seed 同向。硬件型号变化单独解释全部差距的说法因此减弱。具体物理卡／软件确定性、后四轮路径依赖、新旧服务上游路由，以及 Prompt、validator 和 M2 使用方式各自的贡献尚未隔离。旧窗口还有 887 L429 的 32 点整批再生成、12203 L397 的 24 点换入，以及 887 L461 的外部科学内容修正。首批的选择差异发生在这些已记录的后续干预之前。 [训练和请求对照](protocol_report.md) · [A100 首批桥接](learning_phase_d_bridge.csv) · [个案](cases.md)

**当前协议保持在 L493。** 五个 seed 的早期损失、较弱的共同起点数值覆盖及稀薄的可追溯证据链，均降低了继续投入现有新版全预算轨迹的价值。新版仍具备新分子探索和低成本输出交付的能力，6101 首批也是有效的反例。延长预算能回答后期是否追赶，当前证据更适合通过短程配对确定候选质量或训练条件带来的作用。 [逐 seed 结果](learning_summary_by_seed.csv) · [最小配对方案](pilot.md)

**受约束替换具备进入小规模正式 pilot 的候选基础。** 在冻结 IVR B32 中每次只替换一个点。1% 风险减量容忍度内，旧候选有 52 个、新候选有 29 个能同时实现净增严格条件对和 latent／化学尾部不恶化。旧版五个 seed 均有带逐点科学理由的合格候选。新版 12203 在此门槛无通过项，其余新版 L333 批也只有批级理由。优先研究选前证据可复核的同分子严格 EA／样品量对，以及高预测或高跨度区间中的反转、弱响应和离群点。正式启动应冻结同设备训练合同、风险计算精度和独立匹配的数值对照。本次所有替换结果都是代理目标。 [完整替换审计](ivr_report.md) · [五 seed 候选筛查](ivr_pilot_screening.csv) · [最小配对方案](pilot.md)

## 交付索引

| 交付物 | 报告与数据 |
|---|---|
| 1. 新旧协议差异 | [协议报告](protocol_report.md) · [第一批同状态 payload](protocol_l333_payload_parity.csv) · [实发 schema](protocol_payload_schema.json) |
| 2. 五 seed 配对学习曲线 | [曲线图](learning_curves.png) · [逐 seed 汇总](learning_summary_by_seed.csv) · [逐预算配对](learning_paired_by_budget.csv) · [完整前五轮行为](longitudinal_report.md) |
| 3. 假设、反馈与 memory | [假设与反馈报告](protocol_memory_report.md) · [50 批记录](protocol_rounds.csv) · [假设版本](protocol_hypothesis_versions.csv) |
| 4. L333 同状态数值行为 | [同状态报告](l333_same_state.md) · [逐方法逐 seed 指标](l333_metrics.csv) · [逐点数值](l333_selected_rows.csv) · [严格条件对](l333_strict_pairs.csv) |
| 5. 成功与失败案例 | [历史和新版案例](cases.md) · [候选理由和已授权反馈](longitudinal_choices.csv) |
| 6. IVR 可替换候选 | [风险代价报告](ivr_report.md) · [全替换表](ivr_all_single_swaps.csv.gz) · [1/2/5/10% 汇总](ivr_threshold_summary.csv) |
| 7. 下一阶段最小配对重训 | [方案与判定门槛](pilot.md) · [候选与匹配对照](ivr_pilot_screening.csv) |

各报告说明复现入口和口径。仓库归档用 Git 提交及 SHA-256 定位，L333 用于复现的非标签工件另行打包。旧实发 payload 依赖本机原始 spool 和已归档的内容哈希，报告和字段对照可独立阅读。 [文件校验清单](SHA256SUMS) · [非标签冻结输入清单](l333_frozen_inputs_manifest.json) · [CPU Jacobian 清单](cpu_jacobians_manifest.json) · [纵向输入回执](longitudinal_receipt.json) · [数值状态回执](l333_provenance.json) · [替换回执](ivr_receipt.json)

### 用打包输入复现数值结果

从仓库根目录在项目科学 Python 环境下运行。冻结输入包和五个 CPU Jacobian 分卷均为本次评分的直接输入。复现将派生结果写入新建临时目录。

~~~sh
audit=research/purellm_protocol_value_audit_20261205
audit_run=$(mktemp -d /tmp/purellm-reproduce.XXXXXX)
tar -xzf "$audit/l333_frozen_inputs.tar.gz" -C "$audit_run"
for shard in "$audit"/cpu_jacobians/seed_*.tar.gz; do
  tar -xzf "$shard" -C "$audit_run"
done
PYTHONPATH=. python "$audit/l333_compare.py" --frozen-root "$audit_run" \
  --stage-scores-root "$audit_run" --bank-root "$audit_run" --output "$audit_run/metrics"
PYTHONPATH=. python "$audit/ivr_substitutions.py" --frozen "$audit_run" \
  --stage-scores "$audit_run" --bank-root "$audit_run" --output "$audit_run/swaps"
PYTHONPATH=. MPLBACKEND=Agg python "$audit/longitudinal.py" --output "$audit_run/longitudinal"
~~~
