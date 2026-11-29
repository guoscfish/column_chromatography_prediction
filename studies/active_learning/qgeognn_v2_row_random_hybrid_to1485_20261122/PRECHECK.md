# Random 与 Numerical Hybrid32 续跑预检查

原始五 seed、4g row split、B32、L0 固定分母和逐轮从同一初始化重训。
训练读固定 validation 和已授权训练标签。原 test 样本仅走标签清零后的推理路径。

| 方法 | Seed | 已核验终点 | 首个新预算 | 历史点 | 状态 |
| --- | ---: | ---: | ---: | ---: | --- |
| random | 157 | 1005 | 1037 | 22 | 可续跑 |
| numerical_hybrid32 | 157 | 1005 | 1037 | 22 | 可续跑 |
| random | 887 | 1005 | 1037 | 22 | 可续跑 |
| numerical_hybrid32 | 887 | 1005 | 1037 | 22 | 可续跑 |
| random | 2357 | 1005 | 1037 | 22 | 可续跑 |
| numerical_hybrid32 | 2357 | 1005 | 1037 | 22 | 可续跑 |
| random | 6101 | 1005 | 1037 | 22 | 可续跑 |
| numerical_hybrid32 | 6101 | 1005 | 1037 | 22 | 可续跑 |
| random | 12203 | 1005 | 1037 | 22 | 可续跑 |
| numerical_hybrid32 | 12203 | 1005 | 1037 | 22 | 可续跑 |

历史证据包括全局冻结、逐轮 SHA256、L/U 有序状态、前后选样链、标签账本、验证摘要和 fit audit。L1005 的主模型通过原 fit 缓存契约重新核验。
Random 五个 seed 的既有选样逐批对照了原始 U0 单次排列。Hybrid 在 L1005 需要补训成员 1、2 进行首批选样，L1005 验证点直接复用。

以原 Adam、1000 epoch 上限、100 patience、训练 batch 2048 和 CPU 双线程续跑。按历史近端 fit 中位数估计，两并发约 33–66 小时；实际受早停和并发负载影响。维持交流电和唤醒可减少暂停。

当前源码与历史哈希的差异位于 LCMD 梯度模块新增路径。两方法共用的 `state_dict_hash` 定义一致。训练依赖与历史 Git commit 逐文件比对。版本一致的 fish Python 环境沿用历史 OpenMP 启动设置。
冻结的历史工件保持原位，异常或缺档的 seed 按计划标为暂停。

启动入口为本目录 `run.py supervise`，两种方法均调用原 `SequentialSeedContext.fit` 和 `_acquire_next`。Random 仅把原函数的轮数入口上界由 21 放宽至 36，沿用相同的 seed、排列和切片。
训练状态、checkpoint 和选样契约写入本目录 `runtime/`。
