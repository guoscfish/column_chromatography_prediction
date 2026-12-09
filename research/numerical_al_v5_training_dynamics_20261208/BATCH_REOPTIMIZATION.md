# E：同一 Current-U 目标的批内交换

对五个共同 L333 与五个自有 IVR L525 冻结状态运行一次顺序 1-swap 扫描。每移除一个位置，就在完整当前 U 中枚举每个可补入的行，对当前 B31 条件化，保留双端点联合观测块、单位 R、原先验及当前 U 等权目标。每步只接受绝对风险改善大于 1e−10 的替换，最后用完整直接解重算两个 B32 的最终风险。额外改善用原贪心 B32 的风险减量作分母，即 `(R_greedy − R_swap)/(R_empty − R_greedy)`。逐状态表也保留以贪心剩余风险做分母的量；例如 seed 157 L333 为 1.326%，对应预定筛查口径 0.761%。[冻结配置](FROZEN_CONFIG.json) · [运行代码](batch_reoptimization_audit.py)

| 冻结状态 | 相对贪心的额外风险减量 | 换入数 | 贪心与改进 B32 重合 | 达到 1% 机制筛查 |
| --- | ---: | ---: | ---: | ---: |
| 共同 L333 | 0.223%–0.761%，中位 0.237% | 8–17 | 15–24 | 0/5 |
| IVR 自有 L525 | 0.000045%–0.101%，中位 0.00172% | 3–7 | 25–29 | 0/5 |

五个 L525 均在原 CUDA 归档 bank 上复现了整批有序身份，最终风险与原 GPU 收据最大绝对差 8.1e−14。L333 使用已核验的共同 checkpoint 的 CPU 重建 bank，贪心风险逐 seed 与原 CPU 收据一致。在 L333，单扫常可替换大约半个批次，同时代理收益接近。L525 的额外代理收益更小。一次扫描无法证明全局最优。多起点和额外交换轮次未启动。以登记的 1% 筛查口径，两组均为 0/5，因此 E 无新真实标签揭示和拟合，现有测量不支持首轮投入 GPU 检验交换版本。144.2 秒 CPU 墙钟包括整包 SHA 校验、CPU 重放、输出与制图。 [逐状态目标](results/batch_reoptimization/per_state.csv) · [有序 B32 与逐步回执](results/batch_reoptimization/candidate_receipts.json) · [绘图](results/batch_reoptimization/batch_reoptimization.png) · [环境、耗时和散列](results/batch_reoptimization/run_receipt.json)

## 从仓库根复现

输入只需要 V3 L525 的 `fit_receipt.json`、`selection_receipt.json`、`labeled_indices.npy`、`unlabeled_indices.npy`、`model/best.pt`、`acquisition_artifacts/contract.json` 和 `acquisition_artifacts/gradient_bank.npy`。命令并行度使用历史 CPU 工件相同的软件系列。L333 两层归档与 split 路径由脚本在仓库内定位。

```bash
archive=studies/active_learning/numerical_al_v3_long_horizon_20261129/runtime/lease_pause_20261130/v3_resume_bundle.tar.gz
extract=$(mktemp -d)
members=()
for seed in 157 887 2357 6101 12203; do
  route="trajectories_a100/rounds/gradient_ivr32-$seed/round_06"
  for artifact in fit_receipt.json selection_receipt.json labeled_indices.npy \
    unlabeled_indices.npy model/best.pt acquisition_artifacts/contract.json \
    acquisition_artifacts/gradient_bank.npy; do
    members+=("$route/$artifact")
  done
done
tar -xzf "$archive" -C "$extract" "${members[@]}"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  python -m research.numerical_al_v5_training_dynamics_20261208.batch_reoptimization_audit \
  --v3-archive "$archive" --v3-extract "$extract" --output /tmp/v5-batch-reoptimization
```

## 前进后退补充试验

补充试验在执行前登记。仍使用同一 10 个已绑定状态、同一 Current-U 目标和同一个 1% 风险减量口径。确定性前向贪心先构造 64 个互异候选，然后用每次实测完整目标的最小损失删一行，直至 B32。每步按当前保留顺序打破并列。结果与原贪心 B32 对比，完整终值由同一独立直接求解复核。既有 1-swap 结果不变，不探索其他扩张倍数、增加扫描或随机重启。

64→32 前进后退在 10 个状态中 5 个改善、2 个完全持平、3 个恶化。额外风险减量在 L333 为 −0.082% 至 +0.202%，L525 为 −0.092% 至 +0.0016%。相较贪心，最终 B32 分别重合 28–32 和 28–32 行。0/10 达到 1% 筛查。32 次删点条件增量与完整 B32 直接重算最大绝对差为 1.1e−14。34.8 秒 CPU 墙钟，无新训练、API 或标签揭示。贪心已抓住大部分可达代理收益，两个尝试都没有提供值得启动重训的幅度。 [前进后退代码](forward_backward_audit.py) · [逐状态](results/batch_reoptimization/forward_backward.csv) · [有序候选与删点回执](results/batch_reoptimization/forward_backward_receipts.json) · [耗时与散列](results/batch_reoptimization/forward_backward_run_receipt.json)
