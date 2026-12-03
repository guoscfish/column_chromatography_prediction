# 硬件资格

2026-12-02 通过用户指定的 `eias-member.eitech.edu.cn:42023` 到达 EIT 计算容器。本机工作目录与 `~/.ssh` 无 `id_rsa`。端口的 ED25519 指纹与既有可信 EIT 主机记录匹配后，使用本机已配置的 `id_ed25519_eit` 连接。GPFS 实际挂载在 `/1/column_chromatography_prediction`。

| 项目 | 核验 |
|---|---|
| 当前物理 GPU | NVIDIA A100-SXM4-80GB，`GPU-96f867df-160e-9c31-0c4c-de29195f6d70`，最初清点 0 MiB 和无计算进程 |
| 原 V3 参考卡 | `GPU-d7f510b8-0381-d595-9a74-3e331f9c4b32` |
| 驱动与环境 | NVIDIA 595.91.07，Torch 2.10.0+cu128，PyG 2.7.0，NumPy 2.4.6，SciPy 1.17.1，Pandas 3.0.5，scikit-learn 1.9.0，RDKit 2025.9.3 |
| 硬件回放 | 按归档阈值重放 Random 自有 L685 五个 seed。5/5 通过，验证 NRMSE 差值全零，5/5 checkpoint tensor-state 精确一致。 |
| 锁与独立性 | 使用历史共用 `formal_cuda/row4g_b32_20261124/physical_gpu_leases/<UUID>/physical-gpu-0.lock`，结合 `nvidia-smi` 计算进程检查。 |
| 租期 | 可读的 SSH 和容器元数据未提供剩余租期。使用当前已开通实例，台账包含显式的新拟合上限。 |

L685 资格支持在当前设备进行 V4 配对重训。正式 A/B 比较使用该卡重新训练对照，保留 V3 原预测、采集梯度及曲线为归档证据。归档 Random 资格覆盖的状态与 V4 实验来源不同，因此复用范围限定在经独立核查的 branch anchor。

[硬件回执](receipts/hardware/v4_hardware_qualification.json) · [历史阈值回放](receipts/hardware/hardware_parity.json) · [五种子的来源与训练绑定](receipts/hardware/reference_inputs.json)
