# Task E2 共同状态重训

[运行入口](run_task_e.py)采用原资格通过的 A100 运行时与 GPFS 物理 GPU 锁。从 Stage A 核对 L333 共用初态，L653 和 L1005 则通过 V3 完整扩展档案和有序选择、揭示、checkpoint 回执接入。每个状态使用相同 L/U、模型初始化和训练合同，A0 在当前 GPU 上与同菜单其他批一起完整重训。这样可在同一物理设备上配对比较，避免将旧设备的训练结果充当由新设备产生的基准。已通过来源检查的原始 Jacobian bank 与合法 K3 相同状态的缓存分别复用。[共享运行资格](runtime.py) · [后期归档接入](run_fixed_reference.py)

[冻结菜单协议](TASK_E_MENU_PROTOCOL.json)按状态生成 12 个不同的 B32 集合，原 A0、Hybrid K3、潜空间 Core-set、工作残差 R3、Random、两个严格物理轴、冻结随机扰动、两个价值匹配的覆盖差异批次和两个端点 IVR 为优先候选。工作 R3 的当前 L 残差来自按分子分组的 ridge 头，编码器仍为完整 L 训练，作为本菜单探索性代理。价值匹配先要求原 A0 减量的 99%，无可用批时才用冻结的 97% 候选下限，由公开 latent 或化学最近距离改进选择。重复集合和支持不足的设计明确记入回执，由预先登记的备选补齐。所有方法看不到当前 U 真实标签，菜单中的对照只根据公开 X、当前模型信号和已有 L 构造。[菜单代码](utility_menu.py)

运行示例为单 seed L333 小分片。完整运行可使用所有冻结 seed 与三预算；过渡镜像和归档根均由现有授权环境提供。不同 GPU 各使用自己的输出目录和已有物理锁。只有 L653 或 L1005 分片才需要 `--v3` 和 `--archive-authorization`。

```sh
python -m studies.active_learning.numerical_al_v5_comprehensive_20261209.run_task_e \
  --gpu <qualified-index> \
  --lease-file <existing-uuid-lock-file> \
  --hardware-parity <verified-parity-json> \
  --parity-source <verified-parity-source-root> \
  --stage-a <V2-stage-A-root> \
  --anchor-root <verified-L333-anchor-root> \
  --output <unique-persistent-output-shard> \
  --committee-cache <persistent-receipted-committee-cache> \
  --seeds 157 --budgets 333
```

`--prepare-only` 在封存完整分片菜单后正常退出，产生 `pre_reveal_cohort.json`，不揭示当前 U 或执行主模型拟合。用相同分片参数和设备取消该参数即可继续。省略 `--deadline-unix` 保留持久化队列直到计算完毕，提供该选项时在租约截止前预留 420 秒。进程中断重启时先核对已完成结果及文件散列，部分拟合归档后重试。每个状态的 `seed_<seed>/L<budget>/complete.json` 绑定 12 个结果，分片的 `run_completion.json` 绑定全部状态、菜单和已完成拟合分母。

完整三预算五 seed 上限为 180 次主拟合，未命中缓存时另有至多 30 次 K3 辅助成员拟合。持续重训没有新增付费调用和封存测试访问。单独的训练种子扰动重复仍待登记，不能从一次确定性冷启动得到训练噪声方差。当前运行器已通过两个本地单元测试和真实 L525 归档 bank 的冻结菜单见证。该见证用模拟 L 响应和模拟 K3 验证构造、评分及去重，无新训练结果。[数学与数据边界测试](test_utility_menu.py) · [历史真实重训证据](ACQUISITION_UTILITY_AND_HEADROOM_REPORT.md)

## Task E3 分析

```sh
python -m studies.active_learning.numerical_al_v5_comprehensive_20261209.analyze_task_e \
  --shard <first-E2-shard> --shard <second-E2-shard> \
  --output <separate-analysis-directory>
```

默认只验收具有分片终止回执的完整数据。持续运行期间可显式加 `--include-complete-states` 查看已封存的完整 12 臂状态，回执记录缺少的 seed 和预算。分析入口只读取已封存的拟合指标并核对散列，无标签读取。逐状态计算 Spearman 及排除平局的同状态两两符号一致率，按预算和端点总计，并以 seed 为重抽样单位。等价比较保留相对 IVR 差 1% 内及 1–3% 区间，单列设计上与 A0 配对的批次。`finite_headroom.csv` 报告当前菜单的实测最佳相对 A0 的差；`paired_controls.csv` 保留各臂、各 seed 的差值。少于三个有效 seed 时不报重抽样区间，训练重复缺口另列，不以不同选批或跨 seed 波动估计训练噪声。[分析入口](analyze_task_e.py) · [封存校验与统计测试](test_task_e_analysis.py)
