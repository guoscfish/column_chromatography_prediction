# 逐行 Jacobian 同卡资格验证

已归档 V4 的 62 次全池未命中逐行提取耗时中位数为 Phase A 315.8 秒、Phase B 308.7 秒。28 次命中相同 bank 的读取中位数分别为 0.113 秒、0.141 秒。V3 十次 L525/L557 提取约 310–311 秒。优先继续复用同 checkpoint、同顺序及设备合同下的现有 bank。

[缓冲原型](buffered_row_gradients.py)保留每行一次原模型前向、两次标量 VJP、参数拼接顺序及相同形状的设备端 `scatter_add_`。每行只写入缓冲区，一次性向 CPU 传回整块 13.64 MB 的 float32 bank，从原来的 3,330 次设备回传减至一次。`--stage-singletons` 可单独冻结原加载器生成的相同单行输入，然后按原顺序使用。两项都通过同一原型独立测量。可使用已有合格的全零标签图输入，过程没有训练或标签读取。

用真实归档 L333 seed 157 的 checkpoint 和全部 3,330 个外层训练图做本地 CPU 校验。缓冲和加预打包两项都逐位复现 CPU 基准的 float32 bank、IVR 分数和有序 B32。缓冲耗时为 26.19 秒，对照为 26.64 秒。缓冲及预打包合计 26.85 秒，对照为 26.44 秒。CPU 计时不能估算减少 GPU 同步后会快多少。[仅缓冲回执](results/row_gradient_qualification/cpu_buffer_only_L333.json) · [预打包回执](results/row_gradient_qualification/cpu_buffer_staged_L333.json)

```sh
python -m studies.active_learning.numerical_al_v5_comprehensive_20261209.buffered_row_gradients \
  --gpu <physical-card-index> --lease-file <existing-uuid-lock> \
  --hardware-parity <existing-qualified-gpu-receipt> --parity-source <qualified-source-root> \
  --manifest <archived-origin.json> --output <fresh-receipt.json>
```

输入清单包含 `seed`、`checkpoint_state_sha256`，以及 `checkpoint`、`scrubbed_graphs`、`labeled`、`unlabeled` 四项各自的 `path` 与 `sha256`。路径相对于清单所在目录，也可使用绝对路径。GPU 资格与物理锁沿用原运行环境，队列空闲时再运行。先在 seed 887 L333 同卡测试缓冲方案，再用第二张卡和一个中后期状态验证。只有在原始 float32 bank、固定归一化下所有 IVR 单候选得分以及 32 个 canonical 选样顺序全部逐位相同时，才考虑未来轮次接入。回执分别记录预打包、提取和整段耗时、候选显存和失败状态。候选失败时保留原路径。历史 8 行 VJP 抽查通过容差，但之后全池复核发现 seed 887 IVR 只重合 30/32。[历史全池失败回执](../numerical_al_v2_20261127/receipts/RTX3090_POOL_VJP.json)

原型未更改网络内部、现有运行器、训练合同或缓存。保持原 CountSketch 计算，避免重排浮点求和顺序。若同卡测速显示 GPU 仍被频繁同步，可另行对固定单行的池化输出大小及溶剂索引预校验做精确验证。图输入缓存需要绑定原图字节与固定预处理，GPFS bank 缓存继续使用原散列与设备身份。小批量 VJP、改变浮点求和或用 CPU 替代原 GPU 都需要重新资格。[原逐行实现](../numerical_al_v2_20261127/gradients.py) · [逐位与顺序回归测试](test_buffered_row_gradients.py)

## CPU 替代验证

在 V3 Gradient-IVR L525 的真实 seed 157 和 887 上，使用同 checkpoint、有序 L/U、512 维映射和固定尺度，比较原逐行 CPU 提取与封存 A100 bank。由保存的 float64 规范化 bank 恢复 float32 后，再规范化逐位复现 GPU 归档。两个状态的原始 CountSketch 行都只有 0/3,330 逐位一致。两个 GPU bank 均按原顺序重放已登记的 R0。R1 至 R3 使用同 seed 的真 L333 分子分组校准矩阵，作为两种设备间的共同参数。

| Seed | 本地 CPU 秒 | 归档 GPU 秒 | 原始 bank 相对 Frobenius 差 | 原始最大绝对差 | 有序 B32 核验 |
| --- | ---: | ---: | ---: | ---: | --- |
| 157 | 25.54 | 310.99 | 0.000781 | 13.7390 | R0、R1、R2、R3、Fixed-U0 均一致 |
| 887 | 25.77 | 311.50 | 0.000539 | 9.6706 | R0 一致。R1、R2、R3 顺序改变，均保留 32/32 集合重合。Fixed-U0 集合仅重合 31/32 |

seed 887 的可复现选样改变已足以排除将 CPU 提取接入现行冻结生产队列。两组结果均为档案复算，无新拟合或标签读取。[Seed 157 回执](results/row_gradient_qualification/cpu_gpu_v3_157_L525.json) · [Seed 887 回执](results/row_gradient_qualification/cpu_gpu_v3_887_L525.json)

```sh
python -m studies.active_learning.numerical_al_v5_comprehensive_20261209.compare_archived_row_devices \
  --v3-rounds <verified-V3-root>/rounds --graphs-root <zero-target-graphs-root> \
  --crossfit-root <verified-compound-crossfit-root> --output <fresh-results-directory> \
  --seeds 157 887 --round-index 6
```

[CPU 复算入口](compare_archived_row_devices.py)要求各 seed 的零标签图和 L333 分子分组报告。回执保存两个 bank 的摘要、误差、各方法完整 B32 和时间。
