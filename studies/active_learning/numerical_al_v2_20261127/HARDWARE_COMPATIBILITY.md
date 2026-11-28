# CUDA 显卡兼容性

EIT 初始 42004 实例的两张 3090 上有 PureLLM 计算进程。短验证申请共享锁失败，未执行 CUDA 内核。用户随后提供两台独立实例。42077 的 A100 完成了真实 CUDA VJP 和五 seed 的工程复训。42041 的双 3090 用于恢复历史正式比较。两实例使用原 GPFS、PyTorch 2.10.0+cu128、PyG 2.7.0 和版本化研究 release。

## A100

原 3090 CUDA checkpoint 在 A100 上做冻结推理的误差变化极小。使用完全相同历史 Random L365 标签重新训练后，五 seed 验证 NRMSE 差值为 −0.00009、+0.01525、+0.00582、+0.01442、−0.00455。平均绝对漂移 **0.00803**，超过预冻均值门槛 0.0025。seed 887、2357、6101 也超过 0.005 的单 seed combined NRMSE 门槛。按综合端点、历史 forward 和主指标资格表，本次 **NO-GO**。五次工程复训独立登记，不计入新方法的拟合预算。

历史 3090 的 L365 每轮训练加验证在约 **0.164–0.171 秒**。A100 在五个重放中的稳定段约 **0.172–0.175 秒**。整次拟合受早停改变影响较大。两种硬件的选定 epoch 也会变化；每 seed 对照见 [时间与指标 CSV](receipts/a100_parity/hardware_comparison.csv)。A100 采用 8 行同权重诊断，逐行重复逐位一致，分块和 batched VJP 相对 Frobenius 差约 (2	imes10^{-7})。计时为 cold row 0.919 秒、chunk 0.505 秒和 batched VJP 0.306 秒。该小样本没有提供两种显卡在全池采集上的性能倍率。[短时 VJP](receipts/A100_CUDA_VJP.json) · [五 seed 工程回执](receipts/a100_parity/hardware_parity.json)

## 42041 双 3090

五个 Random L365 复训的权重文件、参数哈希、选定 epoch、验证 combined NRMSE 与原 CUDA 归档逐一一致。五 seed 平均绝对漂移为 **0**。采用同一 3090 合同直接复用历史验证对照。GPU 路由修复后的两卡在 8 行短测分别通过逐行 bitwise 重复校验，分块与 batched VJP 对逐行 oracle 的相对误差约 (2	imes 10^{-7})。三个显卡验证会话均使用确定性模式。Stage A 继续使用逐行梯度提取，GPU VJP 的整池替换和跨架构同条件速度估计仍待验证。[RTX 工程回执](receipts/rtx3090_qualification/parity/hardware_parity.json) · [首次 slot 0 短测](receipts/rtx3090_qualification/smoke0.json) · [首次 slot 1 短测](receipts/rtx3090_qualification/smoke1.json)

## 整池 VJP 资格与运行路由

初始双 worker 的 CUDA runtime 在设备环境变量修改前已读取可见设备。NVML 显示两条 QBC 窗口都实际在物理 GPU 0 执行。这两条窗口自然封存后才换新调度。修正版子进程在启动前传入物理 UUID，初始化后交叉验证 PyTorch 的实际 UUID，再使用同一物理租约。两个进程随后分配到两个不同 UUID。初始窗口按原训练合同纳入预测比较，其时钟单独标明发生了占用争用。未重跑任何已封存拟合。

| L333 seed | 逐行秒数 | 批处理秒数 | 512D bank 相对 Frobenius 差 | Gradient-IVR B32 相交 | EMCM-MSE 有序 B32 |
| --- | ---: | ---: | ---: | ---: | --- |
| 157 | 247.13 | 90.50 | 0.001122 | 32/32 | 顺序变化 |
| 887 | 263.48 | 90.49 | 0.000138 | 30/32 | 一致 |

每 seed 核验相同 3,330 行、checkpoint、L/U 顺序、CountSketch 和已封存梯度及 K3 预测。批处理峰值 CUDA 分配约 128.8 MB。预设相对误差上限 (10^{-5})。任一矩阵、singleton 或有序 B32 门槛未过即保持逐行 oracle。两次整池验证均为 **NO-GO**，Stage A 沿用逐行实现，无额外 QGeoGNN 拟合。[整池验证回执](receipts/RTX3090_POOL_VJP.json)


## 实例故障与保留边界

42041 的两个 worker 在 22:31 和 22:33 分别失去 CUDA，发生在 Gradient-IVR seed 2357 和 6101 的 L365 首 epoch 前向。L333 的两个采集批已合法封存。23:39 用新进程、原发布包和正确物理 UUID 单次重试。NVML 仍列出两个 GPU，CUDA 初始化在两个进程均返回 unknown error。未重置 GPU，未重跑已完成窗口。新同规格硬件可凭精确训练资格回执和保留的 L/U、模型及选择回执继续。 [原失败日志](receipts/stage_a_rtx3090/shard-0.txt) · [复试回执](receipts/stage_a_rtx3090/retry_status.txt)

## 42095 A100 SXM 同卡试跑

11 月 28 日，42095 的独立 A100 80 GB SXM 实例可访问原 GPFS。固定 checkpoint 的 8 行梯度短测逐行重复逐位一致。随后在同一物理 UUID 上完成 seed 157 的 Hybrid 和 Ensemble-IVR。两个 L333 回执的主模型、L/U、两份辅助权重和三成员预测哈希一致。六个 B32 均在揭示标签前封存。接受 6 个新主模型拟合及 8 个新辅助拟合，拟合计时分别约 252.31 秒和 270.16 秒。[CUDA 短测](receipts/a100_sxm_42095/smoke.json) · [试跑合同](receipts/a100_sxm_42095/pilot_contract.json) · [配对指标](receipts/a100_sxm_42095/paired_metrics.csv)

42095 的 Hybrid seed 157 与历史 3090 共用 L333 checkpoint 和同一有序首批 B32，L365 的训练与验证 ID、训练配置和初始化一致。验证 NRMSE 为 0.81446 和 0.82334，绝对差 0.00889，超过预冻的单次复训门槛 0.005。这支持在当前 A100 上重跑全部候选和对照。后续批次已分叉，后续预算点的差值同时反映选样和训练变化。[同标签复训核查](receipts/a100_stage_a/matched_l365_drift.json)
