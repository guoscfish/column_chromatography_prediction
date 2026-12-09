# IDT 扩容输入核对

2026-12-09 北京时间晚间，以只读方式核对 IDT 两个容器和 EIAS 42058。IDT 的项目位于 `/fw2604697tvh/column_chromatography_prediction`，两端可读，文件系统 ID 相同。EIAS 原运行目录为 `/1/column_chromatography_prediction`，文件系统 ID 与 IDT 不同。

| IDT 端口 | 物理槽位 | GPU UUID | 分配 |
|---|---:|---|---|
| 42002 | 0 | `GPU-6b59d6fc-27b5-452c-c42d-967269823e3b` | C2 全程，157 / 887 / 2357 |
| 42038 | 0 | `GPU-dd12e9cc-6b93-2370-4f2a-3aa71461818a` | C2 全程，6101 / 12203 |
| 42038 | 1 | `GPU-339921cb-542f-11c9-4a5a-2d9b5a0aa5f4` | D 的融合实验 |

三张卡均为 NVIDIA A800 80GB PCIe，首次核对时计算显存占用为 0 MiB。任务启动以各 UUID 的共享租约和新硬件资格回执为准。C1 晚期及 E 的历史状态实验计划在 EIAS 执行。

两个 IDT 容器的五个 L333 common 快照合约与 EIAS 摘要相同，15 个绑定文件全部通过校验。五个 Task-D L365 参考拟合回执、有序选择与揭示回执的 SHA-256 和 EIAS 相同，参考拟合绑定的 55 个文件在两个 IDT 容器均逐一通过校验。Task-D 根合约和其中的训练代码摘要一致。canonical CSV 和 graph cache 与原冻结摘要相同。现有输入覆盖 C2 全程、D 和三张 A800 的五种子同标签资格验证。

IDT 旧 venv 只含约 42 MiB 的依赖文件，入口 `environment/venv/bin/python` 缺失，现场 CPU 导入检查缺少 `pandas`。两个 IDT 容器和 EIAS 的基础 Python 均为 3.12.3，系统自带的 PyTorch 均为 `2.10.0+cu128`，EIAS venv 使用系统 PyTorch。EIAS 完整的 Python site-packages 为约 817 MiB。新的 IDT 依赖环境须通过生产冻结版本和 CUDA 12.8 检查，然后逐卡进行五种子硬件复训资格验证。

IDT 已有原 V3 L1485 完成及授权回执，实际历史轨迹仍缺晚期训练、梯度及封存文件。原授权还绑定 EIAS L1005 交接的绝对目录。计划中的 IDT 共用 L333 起点任务使用现有锚点与 Stage A 排队合约。需要完整 V3 归档的 C1 和 E 继续在 EIAS 执行。
