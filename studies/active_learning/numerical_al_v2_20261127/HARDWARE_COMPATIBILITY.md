# CUDA 显卡兼容性

EIT 初始 42004 实例的两张 3090 上有 PureLLM 计算进程。短验证申请共享锁失败，未执行 CUDA 内核。用户随后提供两台独立实例。42077 的 A100 完成了真实 CUDA VJP 和五 seed 的工程复训。42041 的双 3090 用于恢复历史正式比较。两实例使用原 GPFS、PyTorch 2.10.0+cu128、PyG 2.7.0 和版本化研究 release。

## A100

原 3090 CUDA checkpoint 在 A100 上做冻结推理的误差变化极小。使用完全相同历史 Random L365 标签重新训练后，五 seed 验证 NRMSE 差值为 −0.00009、+0.01525、+0.00582、+0.01442、−0.00455。平均绝对漂移 **0.00803**，超过预冻均值门槛 0.0025。seed 887、2357、6101 也超过 0.005 的单 seed combined NRMSE 门槛。按综合端点、历史 forward 和主指标资格表，本次 **NO-GO**。五次工程复训独立登记，不计入新方法的拟合预算。

历史 3090 的 L365 每轮训练加验证在约 **0.164–0.171 秒**。A100 在五个重放中的稳定段约 **0.172–0.175 秒**。整次拟合受早停改变影响较大。两种硬件的选定 epoch 也会变化；每 seed 对照见 [时间与指标 CSV](receipts/a100_parity/hardware_comparison.csv)。A100 采用 8 行同权重诊断，逐行重复逐位一致，分块和 batched VJP 相对 Frobenius 差约 (2	imes10^{-7})。计时为 cold row 0.919 秒、chunk 0.505 秒和 batched VJP 0.306 秒。该小样本没有提供两种显卡在全池采集上的性能倍率。[短时 VJP](receipts/A100_CUDA_VJP.json) · [五 seed 工程回执](receipts/a100_parity/hardware_parity.json)

## 42041 双 3090

五个 Random L365 复训的权重文件、参数哈希、选定 epoch、验证 combined NRMSE 与原 CUDA 归档逐一一致。五 seed 平均绝对漂移为 **0**。采用同一 3090 合同直接复用历史验证对照。两卡各自的 8 行短测通过逐行 bitwise 重复校验，分块与 batched VJP 对逐行 oracle 的相对误差约 (2	imes 10^{-7})。三个显卡验证会话均使用确定性模式。Stage A 继续使用逐行梯度提取，GPU VJP 的整池替换和跨架构同条件速度估计仍待验证。[RTX 工程回执](receipts/rtx3090_qualification/parity/hardware_parity.json) · [GPU 0 短测](receipts/rtx3090_qualification/smoke0.json) · [GPU 1 短测](receipts/rtx3090_qualification/smoke1.json)
