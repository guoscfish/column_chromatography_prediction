# Numerical AL V5 算力与归档计划

## 已授权设备的实际核验

北京时间 2026-12-09 00:25–00:28，从预先固定主机公钥的 SSH 入口连通 EIT 42030。GPU 0 和 GPU 1 都是 A100-SXM4 80 GB，当时均为 0 MiB、无计算进程，两个共享锁均可短暂以非阻塞方式取得。P1、H1、A1 原调度使用 GPU 0，V5 优先使用已完成 N0 队列的 GPU 1。运行前再检查进程和锁，执行期间使用已有物理设备共享锁。核验未修改旧实验文件或队列。

- GPU 1 UUID 为 `GPU-0e1e1de5-432b-d649-2272-2e526ce6b2b4`。共享锁为 `formal_cuda/row4g_b32_20261124/physical_gpu_leases/GPU-0e1e1de5-432b-d649-2272-2e526ce6b2b4/physical-gpu-1.lock`。
- 实际 GPFS 根为 `/1/column_chromatography_prediction`；`findmnt` 确认有效文件系统类型为 `gpfs`。代码部署、标准输出、恢复状态和全部原始工件使用这一挂载下的独立 V5 根。
- GPU 1 的 Task D 已通过五 seed L365 确定性复验，开发集 Combined NRMSE 的平均绝对差异为 0。实际 `hardware_parity.json` 的 SHA-256 与本地迁移回执一致，源合同 SHA-256 和 `worktree` 训练器源码 SHA-256 与该设备回执相符。实时环境和路径见 [核验记录](results/eit_initial_audit.json)。
- SSH 和容器环境只读探测未取得平台租期终点。旧研究的付费 API 授权时间属于其独立预算。V5 首个 worker 使用自启动起 60 分钟的操作截止，每个新 GPU 操作前保留四分钟，不把操作截止当成平台租期。平台中断时，已封存工件保留在 GPFS。

首个持久化 worker 的 GPFS 运行根为 `/1/column_chromatography_prediction/numerical_al_v5_training_dynamics_20261208/phase1.Ek6ur9`。约 00:30:13 启动，PID `13941`，00:30:55 复核父进程为 PID 1。绝对操作截止 `1796751013` 为北京时间 01:30:13。它完成一次 L333 重放后在历史权重的逐位一致性条件上停止。重跑 `phase1.1iF82M`（PID `14138`）的操作截止为北京时间 01:35:03（`1796751303`）。该尝试通过同卡 checkpoint 保存开关对照并封存第一份 GPU 行基准梯度。后续 `phase1.fast.DaCCU6`（PID `14366`）复用了完整回执和该梯度 bank。CPU 精确性探针在 epoch 30 失败，队列按原准则回退到 GPU 逐行提取。 [首个尝试](results/phase1_Ek6ur9/disposition.json) · [同卡记录资格](results/phase1_1iF82M/seed_157/L333/parity.json) · [CPU 探针失败回执](results/phase1_fast_DaCCU6/seed_157/L333/fast_bank_failure.json)

北京时间 00:58:39，核验夜间持久化监督进程 `overnight.y07zYi`（PID `14676`，PPID `1`）正在等待同一 GPU 1 的当前 worker，GPFS `worker.log` 已记录操作截止 `1796767200`（06:00）。它只在按照预定操作时限停止后续跑，在异常退出时保留失败回执并等待核查。此截止仍是研究操作约束，平台 GPU 租期未能核实。北京时间 01:14:56，独立 GPFS 观察进程（PID `15369`，PPID `1`）已经发布 `live_summary/status.json` 和配对 CSV，其中三个首轮已封存指标经过摘要核验。 [观察进程和实时摘要核验](results/phase1_fast_DaCCU6/observer_verification.json)

## 分阶段调度

| 阶段 | 调度及新增完整拟合上限 |
|---|---|
| 0 | 复用既有五 seed 硬件复验；冻结实现与训练中记录逻辑；在原样重放时比较最佳权重指纹及预测；核验 VJP 与归档 CountSketch 的尺度、坐标、数值误差。复验的新增拟合计入 Phase 1。批次重优化及旧工件摘要在 CPU 并行。 |
| 1 | 先运行 seed 157 的 L333 和 N0 L525，再以相同规则验证 887、2357、6101、12203。两种轨迹方法共用每个起点的相同 checkpoint 工件。优先 10 次获得训练过程权重的重放与至多 20 次轨迹方法完整拟合；批次重优化和其他机制的完整拟合从同一约 40–60 次首阶段额度列支。同一个冻结菜单的所有批次独立封存后才允许揭示。 |
| 2 | 依据五 seed 筛选、重复率、机制资格与计算开销选择至多三种方法，五 seed 自有轨迹先推至 L429，必要时推至 L461。共用合格 L333 锚点，连续拟合预计每个方法新增 15 或 20 次。 |
| 3 | 至多两个短窗合格方法续至 L653，新增约 30–35 次完整拟合／方法。保留全部五 seed，并与共同训练合同下的 Current-U、Random 和最强已合格数值方法比较。 |
| 4 | 只有前三阶段结果与剩余已授权时间同时支持时，才做新的机制消融、敏感性或中后期验证。累计完整拟合上限 200；所有机制对照与辅助完整拟合同列，有限步训练、梯度提取、CPU 拟合和显存单独计量。 |

既有 N0 自有 L525、L557 的十次重训记录为 32.3–65.3 秒／次，中位数约 42 秒。V5 同卡 checkpoint 记录与关闭记录的两次重放约 35 秒，训练峰值分配显存约 431–433 MiB，峰值保留约 562–564 MiB。V5 首个 128D 全池 GPU 行 bank 实测约 310.26 秒。对同一冻结阶段，EIT 的 CPU 分批、逐行分别耗时 65.83 和 75.89 秒，均未通过既有逐元素梯度等价门槛。两个 CPU 批次在同一 GPU 代理目标上的批末风险都和 GPU 批次精确相同。全池 3330 行的模型输入有 3118 个精确不同的实例，212 行（6.37%）可去重，这些行的 GPU 梯度在该阶段逐位一致。 [分批梯度实测](results/cpu_stage_cal_n0tLXb/result/equivalence.json) · [单行消融](results/cpu_row_cal_qlS5Y8/result/equivalence.json) · [精确模型输入重复](results/cpu_stage_cal_n0tLXb/result/model_input_aliases.json)

## 复用条件和恢复

- N0 `round_00`、`round_06`、`round_07` 对应 L333、L525、L557。三者五 seed 文件均涵盖最佳权重、原有梯度 bank 与揭示回执。初次只读核验未见这些节点的训练中权重；有相同训练的固定轮次捕获需求时做可校验的只读 hook 重放。归档训练历史 CSV 可以辅助解释，不能替代权重。
- 每次复用绑定到源 fit/selection/reveal 回执，核验顺序 L/U、checkpoint、梯度参数布局、端点尺度、输入分割、正式训练配置、CUDA 设备资格和结果指标合同。历史 PureLLM L525 来源独立标记。历史 Random、CW-LCMD 和其它数值控制的复用以对应来源核对为前提。
- 从新 GPFS 根以独立持久化进程启动，标准输出定向到 GPFS，记录 PID、启动探针、实际源版本和截止时间。启动后的健康证据为日志事件、可见 PID 和匹配共享锁，而非只收到 SSH 命令退出码。
- 对每个完成的批次保存封存、揭示、fit、指标与文件摘要。恢复时按这些回执确定已经完成的节点，归档不完整尝试，从最近可验证节点续跑。权限及预算遵照本轮实验委托。

## 夜间续跑

首个筛选进程和即时阶段裁决进程保持独立挂载。另有已验证父进程为 PID 1 的监督进程，日志在 GPFS 的 overnight.y07zYi/worker.log。首个操作截止引起正常停机时，它读取已有状态与回执、续跑缺失冻结状态，并在完整时执行已冻结的推进规则。其他错误先保留现场。研究操作截止选为北京时间 06:00，进入新 GPU 操作前留安全时间。平台实际租期终点仍未取得，06:00 属研究队列的操作上限。未启动、续费或迁移任何计算实例。后续继续沿用 GPU 1 既有共享锁及相同资格，缓存使用与 checkpoint、坐标、设备、代码和行次序匹配的 SHA-256。

[初次 GPU 入口](launch_eit_phase1.sh) · [加速及回退入口](launch_eit_accelerated.sh) · [夜间队列入口](launch_eit_followthrough.sh)

独立结果观察器把已封存、散列匹配的各冻结状态与后续推进决定写入同一 GPFS 下的 live_summary/status.json 和 live_summary/phase1_current.csv。仅汇总通过封存检查的已完成状态，断开本地 SSH 后仍随队列更新。

[独立监督、实时分母及进程核验](results/phase1_fast_DaCCU6/observer_verification.json) · [首个冻结状态 GPFS 原始文件清单](results/phase1_fast_DaCCU6/seed157_L333_gpfs_sha256.txt)

## 2026-12-09 夜间执行结算

05:11:23（北京时间）已封存 10/10 个状态并完成最终裁决。08:40 复查时两 GPU 空闲，研究进程已结束。该轮 25 次新候选拟合包含 L333 的五次新 A0 对照。另有 9 次状态重放和 3 次早期工程重放，合计 37 次 GPU 完整拟合，训练墙时约 1,563 秒。非复用的正式梯度 bank 提取 12,575.6 秒，另有早期封存后复用的 310.3 秒。快速 CPU 分块定位失败仍保留，相关失败探针缺少完整逐阶段计时。峰值显存分配和保留分别为 728,519,168 和 1,134,559,232 字节。GPU 0 未用于 V5。

精简核验归档包含全套 B32、揭示回执、训练日志、验证预测、环境和阶段裁决。大型 checkpoint、梯度 bank 及其清单保留在 GPFS，均已校验散列。付费 API、新付费实例及封存测试标签访问均为 0。

[完整同步与算力回执](results/phase1_fast_DaCCU6/completed_gpfs_transfer_receipt.json) · [GPFS 逐文件散列](results/phase1_fast_DaCCU6/gpfs_full_sha256.txt) · [本地计算台账](COMPUTE_LEDGER.json) · [执行裁决](results/phase2_gate/phase2_decision.json)
