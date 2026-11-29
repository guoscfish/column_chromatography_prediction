# Random 与 Hybrid32 五 seed 远程计算验证

2026-11-24，北京时间。研究目标是把五个固定 seed 的 Random 和 Numerical Hybrid32 续跑从 L1005 推进到 L1485。本次服务器任务是独立验证真实训练负载，正式轨迹仍由本地 supervisor 管理。

## 本地实验

| Seed | Random 最近已验收预算 | Hybrid32 最近已验收预算 |
| --- | --- | --- |
| 157 | L1485，完成 | L1421，正在补训 L1453 选样的成员 2 |
| 887 | L1389，正在训练 L1421 | L1485，完成 |
| 2357 | L1005，排队 | L1005，排队 |
| 6101 | L1005，排队 | L1005，排队 |
| 12203 | L1005，排队 | L1005，排队 |

13:14 审计快照，13:22 supervisor 记录中的运行和排队状态一致。两个运行中的 worker 为 PID 84600 和 88227，每个用 Mac CPU 两线程。现有 supervisor 在 worker 结束后会自动派发队列。约有 95 次评估 fit 和 93 次 Hybrid32 选样成员 fit 未完成，含正在运行的 fit。按历史 L1005 附近的 fit 耗时估算约 41 串行 fit 小时，理想双 worker 约 20.5 小时，另计选样、后续预算增长和暂停。当前活跃轨迹的已完成 fit 约 2.9 秒/epoch，Random887 和 Hybrid157 的单轮中位数约为 12.3 分钟和 67.0 分钟，排除了日志中明显的暂停间隔。

本地启动入口为 `run.py supervise`，由 `caffeinate -i` 保持唤醒，使用 `/Users/fish/miniforge3/envs/fish/bin/python` 3.11.14。预检查记录的 Git HEAD 为 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`，原预注册 commit 为 `a419ea75e7894004aef393cb3734a7ae5e1356a1`。与当前 HEAD 对比，跟踪的核心训练源码一致。本地 OpenMP 启动环境为 `KMP_DUPLICATE_LIB_OK=TRUE`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`。

两种方法逐轮以原初始化重新训练，用相同 Adam、学习率 0.001、batch 2048、最大 1000 epoch、patience 100。固定 row split 包含 333 个初始标签、2997 个初始池样本、416 个 validation 样本和 417 个 test 样本。每轮增加 32 个标签，测试路径只做推理。Random 是冻结的 U0 排列切片，Hybrid32 用三个 QGeoGNN 成员运行原选样逻辑。两条路径均无需 LLM API。

正式续跑验证历史冻结、输入和输出哈希以及逐轮事务，完成的轮次可恢复。训练过程中保存的是最佳模型权重，未保存可恢复的优化器和随机数状态，轮内中断时该 fit 需重训。

## 服务器与依赖

| 检查 | 实测 |
| --- | --- |
| SSH | `eit-hpc`，BatchMode 非交互式执行正常 |
| 操作系统 | Ubuntu 24.04.1 LTS |
| GPU | 双 RTX 3090，24576 MiB/卡，驱动 595.91.07 |
| CUDA、cuDNN | PyTorch CUDA 12.8，cuDNN 9.10.2，CUDA capability 8.6 |
| Python、PyTorch | `/usr/bin/python` 3.12.3，镜像 torch 2.10.0+cu128 |
| CPU、内存 | 容器 cgroup 配额 16 CPU、50 GiB，Intel Xeon Gold 6348。宿主可见 112 CPU 和 251 GiB |
| 共享内存 | `/dev/shm` 25 GiB |
| 项目挂载 | `/1/column_chromatography_prediction`，可读写 GPFS；`/1` 父路径为 overlay |
| 文件系统空间 | GPFS 总体约 115 TiB 可用；根 overlay 约 420 GiB 可用 |
| 软件源 | 服务器直连 PyPI 和 GitHub 超时，清华 PyPI 镜像连接重置；Mac PyPI 下载成功 |
| 实例时间 | 容器 PID 1 于 11:26:14 启动。按两小时租期推算约 13:26 到期，基准保留至多 13:24:30 运行截止。13:25:17 容器已运行 1:59:01，推算约剩 1 分钟。租期推算来自 SSH 启动时间，未读取平台订购倒计时 |

两张卡独立执行实际 CUDA 矩阵运算与反向传播，固定输入的损失均为 1021.2644，梯度范数均为 8.92699。持久环境位于 `environment/venv`，使用 Debian 系统解释器以 `--without-pip --system-site-packages` 创建，保留镜像 CUDA 版 torch。开箱环境缺少 PyG、SciPy、RDKit、scikit-learn 等。Mac 下载 Linux x86_64 CPython 3.12 wheel，经 SSH 上传 `wheels/` 并离线安装。实验核心依赖与本地的发行版本匹配，包括 PyG 2.7.0、NumPy 2.4.6、RDKit 2025.9.3、SciPy 1.17.1、scikit-learn 1.9.0、pandas 3.0.5。镜像 Python 版本及 PyTorch 构建与正式冻结环境有差异。

Linux 使用 LightGBM 4.7.0 和 CPU 版 XGBoost 3.4.1，均只经旧应用间接导入。Mordred 1.2.0 与 NumPy 2、Gradio 6.4.0 与 pandas 3 的包元数据冲突沿用本地已运行的版本组合，环境安装采用已固定的 wheel 集合。镜像开发工具 spin 与新版 Click 也有元数据冲突，基准入口不使用 spin。保留最后的 `pip check` 以及实际模块导入证据。

## 迁移与复现

本地 HEAD 为 `b6b03b9eb62ebc75b7e60a10fbe078492d7efd92`。正式续跑入口 `studies/active_learning/qgeognn_v2_row_random_hybrid_to1485_20261122/run.py` 属于未跟踪工作树，已按实际字节同步，SHA-256 为 `b7b99a6d9a9c1b3e90695bf84b020f88134516795b31807658e2a63d199f2227`。一并同步源码、旧应用模块、冻结协议和五份 split、两方法十份 L1005 有序 L/U 状态及其契约。服务器缺少 rsync，已用 SSH tar 同步，并核对 233 个文件的 SHA-256。将来安装 rsync 的实例可自动用 rsync 传输变化文件。

| 研究输入 | SHA-256 |
| --- | --- |
| `canonical_4g.csv` | `6cbe81311177ae178d10ff75a8f07c41c99a18648ec6104d2ffedca6e912d51c` |
| `graph_cache_4g.pt` | `a48f8ea1ce4f89c5a1ea6d17466e7c7ffa0439edb8ec79bd8b765bad3a97c3ee` |

基准从原 seed 初始化重训，无需上传历史模型权重。正式续跑还需要逐臂冻结记录、22 个历史轮次的契约、L1005 末轮受保护工件及主模型，以及所选后续已完成轮次的工件。此次只同步基准所需的冻结状态及配置。数据和训练状态不通过 GitHub，一并核对 [同步清单](evidence/sync_allowlist.txt)和[远端 SHA-256 凭据](evidence/remote/worktree/.remote-compute-inputs.json)。

## CUDA 适配与对照设计

正式建模入口明确限定 CPU。独立基准从同一 CPU 初始化构造原模型，迁移 PyG 特征批次、模型参数和旧 RBF 的未注册固定中心，将 NumPy 消费的行索引留在 CPU。模型架构、原 Adam 训练和早停、验证、预测与选样代码均复用。训练 PyG DataLoader 使用默认零 worker。checkpoint 通过 CPU 映射载入，然后按验证需要放置。CUDA FP32 使用 IEEE 模式，关闭 TF32。Mac MPS 在隔离进程运行，使用本地原 OpenMP 启动设置。

三 epoch Random/157 对照的 Mac CPU 损失和验证分数逐项复现历史前三个 epoch。该 CPU 对照每 epoch 为 3.425、2.896、3.064 秒，主 fit 10.698 秒。MPS 为 13.057、1.156、1.984 秒，含冷启动的主 fit 18.704 秒。MPS checkpoint 在 CPU 和 MPS 上对相同 416 行验证集的最大绝对差为 3.576×10⁻⁶。两次独立训练的最佳验证 NRMSE 分别为 1.918581 和 1.917660，显示跨设备优化轨迹有数值差异。

## 实测结果

CUDA 冒烟使用 Random/157，三 epoch 耗时 0.804、0.213、0.205 秒，主 fit 1.560 秒，含选样的轮次 1.570 秒。最佳验证 NRMSE 1.918138。训练时 Adam 参数实际更新，输出包含最佳 checkpoint、训练日志、417 行有序推理和 32 条选样。将同一个 CUDA checkpoint 分别在 CPU 和 CUDA 上跑 416 行验证集，最大绝对差 2.503×10⁻⁶，平均 7.469×10⁻⁸，通过预设 atol=rtol=3×10⁻⁴。CUDA 暖态两 epoch 平均 0.209 秒，约为此短测 Mac CPU 的 14.2 倍、Mac MPS 的 7.5 倍；MPS 对照仅两次暖态观测。

下表每个任务都运行真正的 L1005 Hybrid32，一次主 fit 加两次采集成员 fit，每个 fit 上限 15 epoch，随后用原选择器生成完整 B32。A、B、C 都包括 seed 157。B 另有 887，C 再加 2357 和 6101。表中暖态 epoch 用 seed 157 三个 fit 各排除首 epoch 后的中位数。每组总耗时从进程启动计到全部任务退出。按轮次计的吞吐取总训练 epoch 数除以组内最慢一个任务的轮次耗时，剔除了 Python 导入和一次性输入准备。

| 调度 | Seed 157 暖态秒/epoch | 主 fit 秒/任务 | Hybrid32 单轮秒/任务 | 组总耗时 | 含启动 epoch/分钟 | 按轮次 epoch/分钟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A 单卡单 seed | 0.215 | 3.82 | 12.07 | 36.50 s | 74.0 | 223.8 |
| B 双卡各 1 seed | 0.208 | 3.72–3.77 | 11.75–11.79 | 35.57 s | 151.8 | 458.2 |
| C 双卡各 2 seed | 0.522 | 6.63–7.58 | 23.03–24.11 | 49.30 s | 219.1 | 448.0 |

| 调度 | GPU 0/1 显存峰值 MiB | GPU 0/1 全阶段平均利用率 | GPU 0/1 采样峰值利用率 | 容器内存峰值 | 容器平均 CPU 核等效 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1970 / 1 | 6.8% / 0% | 37% / 0% | 2.08 GiB | 0.77 |
| B | 1970 / 2002 | 8.0% / 4.9% | 40% / 30% | 3.33 GiB | 1.47 |
| C | 3967 / 3967 | 25.2% / 26.2% | 99% / 99% | 5.81 GiB | 3.29 |

GPU 和 cgroup 样本约每秒采一次，含 Python 启动、数据准备与保存。容器 CPU/内存也含同一容器里的轻量运维操作。PyTorch 单进程峰值分配约 1.09 GiB，峰值保留约 1.61–1.64 GiB，进程峰值 RSS 约 1.70 GiB。C 把启动时间摊到更多任务，短任务含启动吞吐最高。持续训练使用 B，单 seed 更快，拟合与选样阶段的实测总吞吐也略高于 C。

### 完整 Random 重训

同一冻结 Random/157 L1005，CUDA 实际早停于 216 epoch，最佳 epoch 116，主 fit 44.427 秒，含选样一轮 44.438 秒，暖态约 0.199 秒/epoch。原 Mac CPU fit 为 218 epoch、最佳 epoch 118、865.309 秒，按代码内的 fit 计时约快 19.6 倍。两者初始化哈希一致，验证 NRMSE 分别为 0.668594 和 0.672336。CUDA 生成的 32 个 Random 选样 ID 及顺序与本地已接受的 L1037 批次完全一致。

### Hybrid32 完整拟合与迁移判断

Hybrid32/2357 L1005 的 CUDA 主 fit 完整早停于 327 epoch，最佳 epoch 227，代码内 fit 耗时 67.496 秒，暖态约 0.202 秒/epoch，验证 NRMSE 0.347776。对应冻结 CPU 主 fit 为 254 epoch、566.577 秒、NRMSE 0.351859，初始化哈希一致。13:24:31 预设时限结束时，Hybrid32 附加成员 1 最近保存到 epoch 40。已取回主 fit 和成员 1 日志，完整 K=3 选样轮结果没有生成。

同一 seed 157 的三组短测最佳验证 NRMSE 为 1.312152、1.321444、1.334092。相对 A，B 与 C 分别有 24/32、23/32 个选样 ID 重叠。相同 checkpoint 的推理通过数值容差，独立 GPU 拟合仍会出现可放大到 Hybrid32 选样改变的差异。这一观察不足以将差异归因于 GPU 并发本身。

远程计算值得用于后续较长的训练。对正在运行的正式五 seed 结果，继续由 Mac supervisor 推进。对仍排队的臂，若研究允许明确记录设备边界，优先做确定性 CUDA 复跑与同冻结状态的 Hybrid32 完整轮次配对，再决定在 L1005 交接。正式迁移需要同步对应的冻结 Git 历史、受保护轮次及权重，并通过严格的版本检查或采用经研究确认的跨设备协议。交接时需协调本地队列，避免 supervisor 同时启动同一臂。

## 重用与保存

从仓库根目录执行。GPU 任务固定一个 CPU 双线程进程，每卡一个槽位，多出来的 seed 顺序排队。

```bash
evidence=reports/remote_random_hybrid_gpu_20261124/evidence
python3 scripts/remote_compute.py check
python3 scripts/remote_compute.py sync --source --manifest "$evidence/sync_allowlist.txt"

python3 scripts/remote_compute.py launch --name hybrid-long-b-001 \
  --seeds 157,887 --gpus 0,1 --threads 2 --timeout 600 -- \
  -m scripts.benchmark_qgeognn_cuda --method hybrid --seed '{seed}' \
  --epochs 1000 --progress --output '{output}'

python3 scripts/remote_compute.py status hybrid-long-b-001 --tail 12
python3 scripts/remote_compute.py pull hybrid-long-b-001 --into reports/runtime/hybrid-long-b-001
```

新实例若使用同一基础镜像并把同一 GPFS 挂回原路径，先检查 `environment/venv/bin/python`。如需重建，使用已经保存的 wheel 清单。

```bash
python3 scripts/remote_compute.py env --offline --no-deps \
  --requirements "$evidence/remote/environment/wheelhouse-lock.txt"
```

GPFS 上的 `worktree/` 保存源码、输入和 SHA-256，`environment/` 与 `wheels/` 保存 Linux 环境和可重建依赖，`benchmarks/` 保存独立日志、训练历史、指标、checkpoint 和选样输出。已在首次写入后经多次独立 SSH 会话读回。13:24 的 GPFS 用量为源码和输入 9.0 MiB、环境 819 MiB、wheel 201 MiB、远程基准 596 MiB。最后一次资源核查时，两张卡无计算进程。未通过停机再启动验证持久性。工具已在真实服务器验证两槽三任务的后台排队、GPU 分配、状态查询和结果回收。

自定义镜像可选。复用相同 PyTorch/CUDA 基础镜像加原 GPFS 即可重建本次环境。若后续制作镜像，保存已测试基础镜像版本和需要的系统组件，将科研数据、checkpoint、wheel 清单和结果继续留在 GPFS。此次未操作平台镜像或续费。

原始计时、退出码、硬件采样和 checkpoint 位于 [本地证据目录](evidence/remote/benchmarks/random_hybrid_20261124)。[机器可读汇总](evidence/benchmark_summary.json)和[远程工具用法](../../scripts/REMOTE_COMPUTE.md)一并保存。
