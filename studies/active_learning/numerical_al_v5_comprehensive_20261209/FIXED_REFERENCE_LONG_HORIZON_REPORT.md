# Fixed-U0 Gradient-IVR 长程研究

## 历史证据与待检验问题

独立重算确认，V4 的 Fixed-U0 试验覆盖五个 seed 的 L333–525 同起点轨迹与 L813–909 的 Gradient-IVR 自有状态分叉。在这两个窗口，Fixed-U0 相对 Current-U 的平均归一化 AULC 差为 **+0.002123、+0.001321**，各有 2/5 个 seed 改善。对应终点 NRMSE 差为 **+0.003783、+0.010764**。复算逐轮验证 55 个实测配对预算点、B32 原始 canonical 行顺序、合法揭示及终点散列，并重建未平滑的配对曲线。 [前期及中期逐轮复算](results/fixed_reference_history/v4_paired_rounds.csv) · [逐 seed 配对](results/fixed_reference_history/v4_paired_seed_summary.csv)

| 历史验证窗 | Mean AULC delta | 终点 NRMSE delta | AULC 改善 |
|---|---:|---:|---:|
| L333–525，共同 L333 | +0.002123 | +0.003783 | 2/5 |
| L813–909，Gradient-IVR 同源 | +0.001321 | +0.010764 | 2/5 |

V4 Early 的五个 seed 都在 L333 使用相同有序 B32。四个 seed 的首次有序分叉在 L397、L429、L461、L461，seed 2357 至 L525 完全共享训练状态。V4 Middle 五个 seed 均在 L813 首步分叉。批次集合相同与顺序相同是两个独立条件，训练 DataLoader 的样本顺序会继承进 L，只有顺序和 checkpoint 同时匹配的历史前缀可计作一次拟合。 [来源及散列回执](results/fixed_reference_history/receipt.json)

V3 的五条历史 Current-U 轨迹各有 37 个 L333–L1485 预算点，归一化完整 AULC 平均 0.399740，L1485 平均开发 NRMSE 0.330334。它们包含不同物理 A100 上的封存轮次，下面的分叉设计先用当前 GPU 对归档 L1229 checkpoint 做逐元素 q50 前向核验，两臂在同一新设备按一致协议拟合。V3 长曲线现用于定位归档起点和提供历史基准值。 [V3 分窗重算](results/fixed_reference_history/v3_historical_current_ivr.csv) · [V3 完整轨迹](../numerical_al_v3_long_horizon_20261129/reports/sealed_L1485/RESULTS.md)

## 后期改变积分总体为何值得单独验证

五个历史 L1229 冻结 checkpoint 的 Current-U / Fixed-U0 singleton Spearman 中位数为 0.934。贪心 B32 中位交集只有 15/32，第一处分叉中位是第 2 步。原 U0 已有 29.90% 成为 L，参考矩阵相对 Frobenius 变化中位为 26.46%。在同一历史状态上，Fixed-U0 相对 Current-U 的 Fixed-U0 批后风险低 0.250%，对应原 B32 风险减量的 7.162%。用 Current-U 目标评价该批时，批后风险高 0.197%。总风险和实际消除风险使用不同分母，必须分别报告。近邻目标下的机制差异确实能改变候选排序，仍需真实冷启动判明改变后的行为价值。 [L1229 五状态](results/fixed_reference_history/v4_archived_l1229_replay.csv) · [共同前缀、交换和分布分解](../numerical_al_v4_method_improvement_20261202/FIXED_REFERENCE_IVR_MECHANISM.md)

[历史配对与 L1229 代理图](results/fixed_reference_history/history_and_late_proxy.png)

## 生产定义与独立审计

- V2/V3 的两个 q50 Jacobian 共用参数 CountSketch，形状是 $N × 2 × 512$，行次序为当前 L 后接当前 U。先用该 seed 的固定 L333 总体 SD 分别标准化 V1、V2，随后按双端点等权构造风险矩阵 $M_T$。先验精度和工作观测协方差均为单位矩阵。单位噪声是使线性化信息增量可比较的代理标尺，训练残差及真实测量误差另需实验辨识。 [实际梯度提取](../numerical_al_v2_20261127/gradients.py) · [冻结常数](../numerical_al_v2_20261127/FROZEN_CONFIG.json)
- 正式 bank 使用推理模式的 q50 梯度，包含推理输出的裁剪边界。冷启动重训还包含 q10/q90 pinball 和分位数 crossing 项。两者分别定义选点代理和真实训练。
- 对 $T=U$ 及 $T=U_0$，条件化精度相同。候选的分块 $J_i$ 仍限制在当前 U。独立测试用稠密线性求解逐一计算候选加入前后的 $\operatorname{tr}(M_TP^{-1})$，和正式 Woodbury 路径的 singleton、全批顺序、终态风险一致。测试也覆盖带非对角元素的正定观测协方差和打乱顺序的 canonical 映射。$T=U=U_0$ 时两种实现的完整得分及有序批次完全一致。 [IVR 实现](../numerical_al_v4_method_improvement_20261202/ivr.py) · [独立测试](test_fixed_reference.py)
- 改共同噪声 $R=sI$ 与保持 $R=I$ 同时改先验精度 $\lambda'=s\lambda$ 的后验协方差仅差正比例 $s$，两者有一致的贪心选择。测试比较了全部 singleton 及终态风险的比例。这直接约束 Task A 中对标量残差噪声变化的归因。 [独立测试](test_fixed_reference.py)
- 等权 Facility Location 的已购参考点距当前 L 中同一 canonical 点为零，因此在目标计算中只贡献零项。对 $U_0=U\cup A$，固定目标及逐步边际减量是当前目标乘 $|U|/|U_0|$。V4 先抽取、按规范候选顺序求和，再乘固定比例，从浮点计算层面保留剩余候选的同分先后。独立平方距离穷举重算覆盖成本与重复行 ties，追加核看既有 50 个状态的完全一致回执。该恒等式适用于均权且含全部当前 U 的这两个 FL 参考，IVR 中已购点仍有剩余单位观测代理方差。 [Facility Location 实现](../numerical_al_v4_method_improvement_20261202/facility.py) · [50 状态回执](../numerical_al_v4_method_improvement_20261202/diagnostics/facility_equivalence.json)

## 本轮生产试验

**C1** 使用 V3 Current-U 的五个 L1229 锚点。运行器核验 V3 完整延伸授权及生产任务发布清单，重建每 seed 的有序选点和已购历史，再逐元素重放归档 q50。首步从 SHA 绑定的整批折叠前梯度 bank 重放原 Current-U 有序 B32，两个目标共用这些梯度。新批次先封存两臂选择，再通过受限 label store 揭示。两臂各连续走三轮，总计最多 30 次新拟合和 20 次首步之后的梯度提取。预计单卡约 2.1–2.9 小时，持续保存每轮工件和未完成尝试。

**C2** 从完全相同的历史 L333 状态跑独立的 Fixed-U0 和 Current-U 至 L1485。同 UUID 共享锁及同训练合同限制跨设备非配对差异。运行器只在同一未分叉的前缀及真实有序 B32、L/U、checkpoint 全部相等时共享下一次拟合。一旦分叉，两臂继续按各自的有序轨迹训练。原始保守上限为 360 次拟合，L333 后可共享至少五次拟合，额外节省取决于实际前缀。原历史 V3 若通过同设备逐 seed 重训及全轨迹资格复用，将只需训练新的 Fixed-U0 分支。这个复用需要独立核验，现有历史曲线维持独立标识。

旧 V4 阶段推进结果与门槛均保持原样。本轮按委托补做 C1、C2，并使用所有预定 seed 和原始开发轨迹。最终比较应同时呈现完整 AULC、后段 AULC、终点及达到共同阈值的右截尾预算，并报告严格单因素差分误差。第一步的共同状态效应和后续已分叉轨迹的整窗效果分别解释。

命令中的 `$gpu_index` 是当前实例的设备索引，`$shared_lease` 是跨实例相同物理 UUID 已有的 GPFS 锁文件。

```sh
python -m studies.active_learning.numerical_al_v5_comprehensive_20261209.run_fixed_reference \
  --mode late --output "$late_output" --gpu "$gpu_index" --lease-file "$shared_lease" \
  --deadline-unix "$operator_deadline" --hardware-parity "$device_parity" \
  --parity-source "$parity_source" --stage-a "$v2_stage_a" --anchor-root "$formal_trajectories" \
  --v3 "$v3_trajectories" --archive-authorization "$v3_extension_authorization"
```

C2 使用 `--mode full` 和另一输出目录。两个模式都使用相同输出目录重启来复验并接续封存状态。明确提供 `--deadline-unix` 时，进入下一 GPU 操作前保留 420 秒。未提供时持续到任务完成或资源不可用。现场 C1 全部完成后，可运行只读复用审计，将 20 个 Current-U 锚点及实际重训点、15 次有序 B32 和完整 V3 轨迹同时绑定。在审计通过前继续保留新训练的配对控制。 [执行入口](run_fixed_reference.py) · [统一设备资格](runtime.py) · [历史控制复用审计](verify_fixed_reference_control.py)

可选 C2 入口先在 CPU 上核对当前物理 GPU 的五个已封存 C1 种子，要求其中 15 次真实 Current-U 重训的 checkpoint 张量状态及验证 q50 逐元素相等，三轮每种子的有序 B32 和揭示封存均匹配。随后核对 V2 Stage A 与 V3 的 L429 拼接，按已封存的行序和梯度重新运行五种子全部 180 次历史 Current-U 有序选择。输出 `control_reuse_proof.json` 记录 185 个历史点及源文件摘要。入口通过后只新训练 Fixed-U0，最多 180 次拟合，并保留统一的 C2 完成态、每轮开发集预测和分析格式。历史 Current-U 权重和原始证据保存在 V2/V3。可先用 `--prove-only` 和独立输出目录验证，预检失败时可在新的正式 C2 路径启动原定新训练。当前尚无现场 C1 完整结果供此可选入口通过审计。 [可选复用入口](run_fixed_reference_reuse.py) · [复用检查测试](test_fixed_reference_reuse.py)

42058 的只读 CPU 抽查覆盖五个种子的 L333、L365、L397、L429、L1229 和 L1453。30 次有序 B32 回放全部与双重摘要认证的源记录精确匹配，用时 55.24 秒。五个 L429 拼接的拟合记录一致，180 个历史采集状态都有行式梯度和封存摘要。15 个本地 C 测试通过。现有分析入口也完成了 74 个合成格式测试点的复核，未读取测试标签。正式 C2 仍须通过完整回放及 C1 同设备重训门槛。

完成态分析程序按原始预测独立重算误差，再输出配对分窗 AULC、逐 seed 终点、精确枚举五 seed bootstrap 区间、阈值事件及右截尾标记、严格条件差分和计算耗时。分析只在封存后访问开发集标签。 [完成态分析](analyze_fixed_reference.py)
