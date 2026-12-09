# Task C 跨主机分片汇总

分别汇总 C1 和 C2。C1 对应 `late`，使用 L1229 至 L1325。C2 对应 `full`，使用 L333 至 L1485。每个 seed 的 Current-U 和 Fixed-U0 必须来自同一个合格 GPU 的同一封存分片。跨 seed 的设备归属和资格回执由汇总收据逐个保存。

## 从 IDT GPFS 拉取已封存工件

在工作站运行下列命令。`file-list` 从每个已完成分片读取终止回执，并输出可用于 `rsync` 的相对路径。示例中的远端命令只读已登记的路径。每个远端分片对应一个全新的本地镜像目录。

```sh
ssh <idt-host> 'cd <verified-release-root> && PYTHONPATH=src python -m studies.active_learning.numerical_al_v5_comprehensive_20261209.merge_fixed_reference_shards file-list --mode late --shard <sealed-idt-shard>' > <local-file-list>
rsync -a --files-from=<local-file-list> <idt-host>:<sealed-idt-shard>/ <fresh-local-shard>/
```

对每个设备用 `parity-file-list --parity <IDT-GPU资格目录>/hardware_parity.json` 生成六文件清单，再从该资格目录拉取五份 seed 回执及顶层资格。另拉取原 `--parity-source` 目录下已登记的 `contract.json`。分片清单保留配对、选点、揭示与拟合回执、当前 L/U 坐标和验证预测数组。模型权重与 Jacobian 归档继续放在计算端，合并收据保留它们已声明的链接。

## 核验与分析

```sh
python -m studies.active_learning.numerical_al_v5_comprehensive_20261209.merge_fixed_reference_shards merge \
  --mode late --shard <local-shard-a> --shard <local-shard-b> \
  --parity <local-gpu-a>/hardware_parity.json --parity <local-gpu-b>/hardware_parity.json \
  --parity-source <local-original-qualification-source> --output <fresh-merged-root>

python -m studies.active_learning.numerical_al_v5_comprehensive_20261209.analyze_fixed_reference \
  --run <fresh-merged-root> --output <analysis-root>
```

默认要求五个登记 seed 完整、无重复。若只做明确限定的阶段检查，为每个选择的 seed 加 `--expect-seed`。合并会核对原始工作器、Stage A 及 V3 祖先散列，逐设备五 seed 资格，终止分母与每轮 CSV，以及两个策略分支的完整有序 L/U、参考集、B32 和揭示角色。汇总过程以原子写入产生 `merge_receipt.json` 和原始分片元数据镜像，读取零标签。后续分析复算既有开发集指标。合并结果的资格记录采用逐 seed 归属，适用于配对分析，单设备的历史控制复用继续查验原设备分片。[汇总与镜像清单入口](merge_fixed_reference_shards.py) · [合并及分析回归测试](test_merge_fixed_reference_shards.py)
