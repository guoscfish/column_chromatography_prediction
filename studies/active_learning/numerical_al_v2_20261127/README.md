# Numerical Active Learning V2

4g Row-level、五 seed、L333 起点、B32。主报告见 [中文总报告](RESULTS.md)。研究分支 `codex/numerical-al-v2-20261127` 从远端 main `3f1d9aee7` 派生。研究目录之外的历史源码和 PureLLM 运行合同保留在原分支。

| 证据 | 入口 |
| --- | --- |
| 555 个 CUDA 预算点、正式协议和历史方法 | [实现审计](IMPLEMENTATION_AUDIT.md) · [协议兼容性](PROTOCOL_COMPATIBILITY.md) · [方法库存](HISTORICAL_METHOD_INVENTORY.csv) |
| 原论文、代码与本项目迁移边界 | [文献](LITERATURE_REVIEW.md) · [论文实现矩阵](PAPER_TO_IMPLEMENTATION_MATRIX.md) |
| 新选择器、后验、算法与数值合同 | [方法定义](METHOD_DEFINITIONS.md) · [冻结配置](FROZEN_CONFIG.json) · [归档回执](FROZEN_ARCHIVE_RECEIPTS.json) |
| 冻结权重诊断、开发验证校准及 PureLLM | [冻结状态](FROZEN_STATE_DIAGNOSTICS.md) · [后验资格](POSTERIOR_QUALIFICATION.md) · [机制分析](MECHANISM_ANALYSIS.md) |
| 运行状态与预算 | [Stage A 清单](STAGE_A_WORKLIST.csv) · [计算台账](COMPUTE_LEDGER.json) · [推进决策](NEXT_STAGE_DECISION.md) · [硬件资格](HARDWARE_COMPATIBILITY.md) · [限制](LIMITATIONS.md) |

## 本地复现

在独立 worktree 根目录用已有科学 Python 运行。Mac 上使用 Python 3.11.14、PyTorch 2.10.0。历史提取从归档读取验证工件。完整 CPU 重放需要从历史 GPFS 只读取得对应目录结构中的 20 份 Random 权重及 L/U 和回执，并取得各 seed 历史 Hybrid L333 的辅助成员 1、2 权重和 fit audit。分析入口按档案比对关键工件的 SHA-256。临时 NPZ 包含可见验证真值和参数，保存在研究输出目录之外。

```bash
study=studies.active_learning.numerical_al_v2_20261127
folder=studies/active_learning/numerical_al_v2_20261127
python -m "$study.audit_archived_cuda" --help
python -m "$study.capture_frozen" --anchor-root "$ANCHORS" --output "$CAPTURE"
python -m "$study.capture_frozen" --anchor-root "$ANCHORS" --output "$EXACT" --round 0 --gradient-mode exact-subset
python -m "$study.capture_frozen" --anchor-root "$ANCHORS" --output "$SKETCH" --round 0 --gradient-mode full-sketch
python -m "$study.analyze_frozen" --capture "$CAPTURE" --gradient-capture "$SKETCH" --output "$folder/frozen_results"
python -m "$study.analyze_gradients" --capture "$EXACT" --output "$folder/frozen_results"
python -m "$study.analyze_emcm" --anchor-root "$ANCHORS" --capture "$CAPTURE" --scratch "$SCRATCH" --output "$folder/frozen_results"
python -m "$study.ensemble_diagnostics" --help
python -m "$study.gradient_qualification" --help
python -m "$study.audit_purellm" --help
python -m pytest -q "$folder/tests" tests/active_learning_v2/test_block_ivr.py tests/active_learning_v2/test_lcmd.py tests/active_learning_v2/test_gradient_sketch.py tests/active_learning_v2/test_gradient_bank.py tests/active_learning_v2/test_sequential_b32.py
```

## CUDA 入口

方法运行器需要经历史 source receipt 校验的 `scripts/studies/run_qgeognn_cuda_three_methods.py`、`scripts/benchmark_qgeognn_cuda.py`、原科学环境和原 GPFS 的 Random/Hybrid 冻结工件。Stage B 的 CW 对照还校验历史 CW 适配器。同一进程独占一物理卡，使用 PureLLM 共用的 lease 文件和运行进程检查。Stage A 每个命令只处理一个 seed 的一个窗口。下例对应待运行清单第一行。

```bash
export PYTHONPATH="$NUMERICAL_RELEASE:$LEGACY_WORKTREE"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m studies.active_learning.numerical_al_v2_20261127.run_cuda \
  --stage A --method qbc32 --seed 157 --gpu "$FREE_GPU" \
  --anchor-root "$HISTORICAL_SUITE/trajectories" --lease-root "$HISTORICAL_SUITE" \
  --output "$NEW_RESULTS/stage_a/qbc32-157"
```

遍历 [25 个待运行任务](STAGE_A_WORKLIST.csv) 前应取得可用租期与通过 CUDA smoke。Stage B 的新方法依赖冻结规则生成的推进回执；Stage C 没有自动入口。

42041 的 12 条完整窗口和两条 L333 封存批次已保留在 GPFS。使用新 3090 的五 seed 资格回执和各物理卡 smoke 回执，以同一 `--output`、两路分片和 `--continue-verified-hardware` 启动队列。该路径核对训练、学习预算、数据、固定起点及采集数学依赖，并单独封存物理 UUID 和代码变化。已经完整的窗口跳过。没有完整拟合回执的训练工件需要审计确认，队列拒绝静默重复拟合。[当前运行状态](stage_a_status/new_window_status.csv) · [CUDA 事件证据](HARDWARE_COMPATIBILITY.md)

42095 的 A100 单 seed 配对试跑使用独立入口。先在同一物理卡上运行 `cuda_vjp_smoke`，将回执写入 `$A100_RESULTS/qualification/smoke.json`。随后运行下列命令。两个方法共用冻结的 L333 主模型和两份归档辅助权重，之后都在 A100 上拟合至 L429。

```bash
python -m studies.active_learning.numerical_al_v2_20261127.run_a100_pilot \
  --gpu "$FREE_GPU" --anchor-root "$HISTORICAL_SUITE/trajectories" --lease-root "$A100_LEASE" \
  --smoke "$A100_RESULTS/qualification/smoke.json" \
  --output "$A100_RESULTS/ensemble_ivr_hybrid_seed_157"
```

该入口将验证点、配对指标和 CUDA 回执写入 A100 试跑目录。正式 3090 进度依照原 Stage A 清单统计。

42095 的全量同卡 Stage A 入口复用两个已验证的 seed 157 A100 窗口。它锁定同一 A100 物理 UUID 和软件环境，调度五种候选方法与三个对照，保留每条轨迹的运行合同和逐轮回执。

```bash
python -m studies.active_learning.numerical_al_v2_20261127.run_a100_stage_a \
  --gpu "$FREE_GPU" --anchor-root "$HISTORICAL_SUITE/trajectories" --lease-root "$A100_LEASE" \
  --smoke "$A100_RESULTS/qualification/smoke.json" \
  --pilot "$A100_RESULTS/ensemble_ivr_hybrid_seed_157" \
  --output "$A100_RESULTS/stage_a_same_card"
```

同卡局部响应可使用 `summarize_local_response --stage A --include-stage-a-controls` 审计。该批使用复训的 A100 Random 计算共同阈值，并使用复训的 A100 Hybrid 计算配对差异。[运行合同](receipts/a100_stage_a/queue_contract.json)

11 月 28 日封存全部 A100 窗口和审计。可使用 `python -m studies.active_learning.numerical_al_v2_20261127.summarize_a100_stage_a --summary "${A100_EXPORT}"` 复核同卡汇总与入围判定。[封存结果](receipts/a100_stage_a/full/method_summary.csv)

同卡 Stage B 入口读取 [A100 筛查判定](receipts/a100_stage_a/full/a100_screening_decision.json)，核对同设备 Stage A 汇总及其局部响应审计，再从冻结 Random L813 状态执行 15 个窗口。预算、阈值和后续推进规则见 [Stage B 合同](receipts/a100_stage_b/queue_contract.json) 与 [冻结规则](A100_STAGE_B_CONFIG.json)。

```bash
python -m studies.active_learning.numerical_al_v2_20261127.run_a100_stage_b \
  --gpu "$FREE_GPU" --anchor-root "$HISTORICAL_SUITE/trajectories" --lease-root "$A100_LEASE" \
  --stage-a "$A100_RESULTS/stage_a_same_card" --decision "$A100_A_DECISION" \
  --output "$A100_RESULTS/stage_b_same_card"
```

真实集成诊断使用固定 Random checkpoint 作为成员 0。L333 的 K3、K5、K10 是同一有序成员列表的前 3、5、10 个。L525 和 L1005 各补两个 A100 成员，L813 校验并复用 Stage B 同状态 Hybrid 成员。同卡 65 次新增辅助拟合和实际 K3/K5/K10 分析均已完成。[成员冻结计划](A100_ENSEMBLE_DIAGNOSTIC_PLAN.json) · [集成比较协议](NESTED_ENSEMBLE_PROTOCOL.json)

已完成的 15 个较晚冻结状态可用 `capture_frozen --round 6 --round 15 --round 21 --gradient-mode full-sketch` 和 [较晚后验入口](diagnose_late_posteriors.py)复现。同状态 K3 成员齐备后，传入 `--ensemble-root` 加入经验协方差、IVR 和 EMCM 的联合诊断。[较晚状态报告](LATE_POSTERIOR_DIAGNOSTICS.md)

较晚状态的 Expected Model Change 使用 [EMCM-MSE 重放入口](diagnose_late_emcm.py)。它读取同状态 K3 预测和既有全网梯度，不增加拟合或揭示候选标签。L525/L1005 已从新封存 A100 成员包完成重放，L813 已从 Stage B 封存工件完成零拟合重放。

[Stage B 中期同卡配对](receipts/a100_stage_b/full/same_card_pairs.csv) · [Stage C 判定与预算](receipts/a100_stage_b/full/stage_c_proposal.json)

[L813 同状态零拟合诊断回执](receipts/a100_stage_b/l813_pool_replay/receipt.json)

[真实 A100 集成及晚期 EMCM 结果](NESTED_A100_DIAGNOSTICS.md)
