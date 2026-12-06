# Seed 2357 补跑

**五个计划 seed 的 L525–653 同起点配对均已封存。** 本次补跑在 2357 新增 5 次 A1 拟合和 4 次 A2 拟合，四个 IVR 节点各自生成一份新梯度 bank。A2 API、桥接拟合及封存测试标签读取均为零。原 B 的五组结果继续有效，E-887 同序复用已有拟合。合计 **69 次新增拟合、20 份新梯度 bank、45 份验收通过的 LLM 方案**。 [补跑执行回执](results/a/recovery_2357_L653/a_execution_receipt.json) · [五 seed 轨迹分母](results/a/five_seed_with_supplemental_2357/a_trajectory_completion.csv)

原归档保留首次 L493→525 的科学拒绝和四组完整配对。应用户补齐第五组的要求，从已封存的 L493 另开一条补跑记录。在原模型、设备和比较口径下，新请求使用独立客户端请求 ID，供应商载荷与原请求完全相同。冻结科学校验和每份方案的一次定向修复额度继续适用。 [原结果](RESULTS.md) · [原终止回执](results/a/final_L653/terminal_failures/2357.json)

首份补跑答卷在原 Astra/xhigh SSE 路由回传后通过科学校验。该次请求与原请求的供应商载荷 SHA-256 均为 `ee4aa356b6953df86e890ea2a1e49e9f64e2c33d76f772de2301c813f7afee7b`。原 L493 checkpoint SHA-256 为 `1479737709223496fdbf8bedeba5096eab66b6c793424bbdf09922e0a6ff6364`。初始 L333 到 L493 的逐轮 checkpoint、combined NRMSE 与 V1/V2 RMSE 均与已发布表格精确一致。

补跑只含五个 A1 新节点 L525–653。实际新 L525 封存后，才从同一权重、有序 L/U、已观测状态及端点尺度启动 A2。其四个后续节点使用独立 Current-U Jacobian bank。该分支的补跑根为 GPFS 研究根下的 `a_recovery_2357`，原 `a`、B 及旧梯度 bank 状态维持各自的历史档案。

## 2357 同起点配对

| 预算 | A1 继续 PureLLM | A2 切换 IVR | A2−A1 NRMSE |
| ---: | ---: | ---: | ---: |
| L525 | 0.444498 | 0.444498 | 0.000000 |
| L557 | 0.428480 | 0.397876 | −0.030604 |
| L589 | 0.408696 | 0.390444 | −0.018252 |
| L621 | 0.384710 | 0.387688 | +0.002978 |
| L653 | 0.379277 | 0.399452 | +0.020175 |

2357 的 L525–653 局部 AULC 从 **0.408443** 降至 **0.399496**，L333–653 全路径 AULC 从 **0.449825** 降至 **0.446246**。切换在早期两个节点误差较低，最终 NRMSE 高 **0.020175**（相对高 **5.32%**）。 [补跑逐轮结果](results/a/recovery_2357_L653/a_per_round.csv) · [补跑条件响应](results/a/recovery_2357_L653/a_condition_response.csv)

## 合并后的五组结果

| 指标 | A1 五组均值 | A2 五组均值 | A2−A1 | 改善 seed |
| --- | ---: | ---: | ---: | ---: |
| L653 combined NRMSE | 0.384330 | 0.376410 | −0.007920 | 3/5 |
| L525–653 局部 AULC | 0.424298 | 0.415449 | −0.008850 | 3/5 |
| L333–653 全路径 AULC | 0.511267 | 0.507727 | −0.003540 | 3/5 |

按 seed 平均，L653 相对改善 **1.65%**。终点改善的 seed 为 887、6101、12203，局部 AULC 改善的 seed 为 2357、6101、12203。合并后平均切换优势仍存在，方向随 seed 和读数变化。本轮支持后续开展固定共同状态的短窗验证。历史全程 IVR 继续作为参照，B 主线数值诊断的结论沿用原分析。 [逐 seed 配对](results/a/five_seed_with_supplemental_2357/a_paired_aulc.csv) · [配对汇总](results/a/five_seed_with_supplemental_2357/a_paired_summary.csv) · [五条学习曲线](results/a/five_seed_with_supplemental_2357/a_learning_curves.png)

补跑共 7 笔物理 API 请求，包含 5 次首发和 2 次定向修复，估算 **7.003360 网关单位**。合并台账共 65 笔物理请求，保守占用 **68.750326 / 90 单位**，实际扣费尚未逐笔对账。新的 A1/A2 拟合墙钟分别为 **247.16 / 249.13 秒**，A2 梯度提取另计 **1,242.13 秒**。 [合并 API 台账](results/api/with_supplemental_2357/api_summary.json) · [补跑 GPU 成本](results/a/recovery_2357_L653/a_gpu_cost.csv)

## 恢复与报告

EIT 入口使用原 GPU0 物理锁，在已有补跑根复核每一个状态和回执。

```bash
bash "$RECOVERY_DEPLOY/research/llm_numerical_revision_stagewise_20261206/run_recover_seed2357_eit.sh" "$GPFS" both
```

Mac 回执中转使用原预算账本和同一已资格的逻辑槽。EIT 补跑部署路径传给环境变量 `STAGEWISE_REMOTE_DEPLOY`，新作业 ID 以 `a1-formal-B-2357-` 开头。新状态、答卷和新增成本保存在补跑记录。

五组汇总从原四配对归档和补跑归档读取，比较以前核对 2357 原有的 L333–493 指标与权重散列。运行结果写到新的汇总目录。

```bash
python -m research.llm_numerical_revision_stagewise_20261206.summarize_continuation \
  --collected "$ORIGINAL_A_ARCHIVE" --supplemental-2357 "$RECOVERY_A_ARCHIVE" \
  --api-journal "$STAGEWISE_PRIVATE_JOURNAL" --output "$COMBINED_A_ARCHIVE"
```
