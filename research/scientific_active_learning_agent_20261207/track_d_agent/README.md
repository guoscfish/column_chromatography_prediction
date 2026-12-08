# Track D · Scientific Active Learning Agent

A1 uses two primary model calls per B32. The planner identifies competing explanations and may request up to four numerical tools within eight cost units. The integrator receives the entire eligible U, the same scientific history and the diagnostics actually returned. It chooses the final B32 and states how it treated each receipt. A deterministic host checks candidate membership, unique IDs, budget, physical comparisons, batch dependencies and observed or numerical citations before the label store opens. A failed validation has one recorded repair attempt. A transport retry requires a provider receipt explicitly marking it safe and no provider response ID.

The state, plan, numerical receipts, provider requests and decisions are SHA-bound to the checkpoint and ordered L/U view. The host reuses the original V4 frozen L333 anchor and QGeoGNN refit implementation. The score from training and early-stopping validation is written to evaluation receipts. The model sees authorized measurements, premeasurement error, assigned scientific evidence, and the refit error on newly acquired training observations explicitly marked as resubstitution. The sealed test set stays closed. Actual traffic and costs are recorded by the provider gateway.

The eleven tools cover learning state, prequential errors, strict contrasts, model response, Current-U Gradient-IVR, training-aware acquisition, coverage, joint B32 suitability, hypothesis evidence, tool reliability and full-U retrieval. IVR reports independent joint gain and ordering-dependent conditional marginal gains. It carries the observed historical mismatch between posterior variance reduction and true refitting utility. The training-aware tool returns `unavailable` pending qualification by Track A. Scientific hypotheses preserve prior versions through the existing M2 mechanism. Decision memory carries three rounds of scientific priorities, tool use and observed feedback.

## Run and recover

Offline archival preview checks five SHA-verified L333 planning packets and discards the outbox. It makes zero API calls, refits and new label reveals.

```sh
python -m research.scientific_active_learning_agent_20261207.track_d_agent.preview \
  --receipt /tmp/A1_ARCHIVED_L333_PREVIEW.json
python -m pytest -q research/scientific_active_learning_agent_20261207/track_d_agent/test_agent.py
```

Use the qualified GPU environment for real stage and advance calls. `data-root` is the repository snapshot that includes the audited historical scientific data and split files. `source` is the archived P0 Task D runtime containing the common L333 states and verified provider route. The remote worker stages requests and resumes from provider receipts delivered by the local gateway.

```sh
python -m research.scientific_active_learning_agent_20261207.track_d_agent.run \
  --mode stage --output "$A1_OUTPUT" --data-root "$DATA_ROOT" \
  --source "$ARCHIVED_P0" --anchor-root "$FORMAL_TRAJECTORIES" --stage-a "$STAGE_A" \
  --lease-root "$A100_LEASE_ROOT" --deadline-unix "$WORKER_CUTOFF_UNIX" \
  --gpu 0 --seed 157 --round 0
```

After dispatch of the planning request, rerun with `--mode advance` and the same seed and round. The validated plan stages the final request. After its reply, advance again to validate, freeze, reveal and refit. An interrupted round is replayed from immutable receipts using the same invocation. Increment the round after a `SEALED` receipt. To inspect results, run the module with `--mode summary --output "$A1_OUTPUT"`.

A1 uses the same archived L333 wire as P0, P1 and H1. An advance on an alternate A100 requires the same five-seed P0 L365 parity receipt as P1 and H1, supplied via `--hardware-parity`. The runner records the selected hardware basis in `hardware_admission.json`. A1 has one worker per output root and one main refit per completed round. The first comparison denominator is 5 seeds × 10 refits. The real smoke should first seal one or two rounds.

## Mechanism comparisons after smoke

At a shared checkpoint with exposure, model, turns and budgets matched, first compare the fixed H1 diagnostics to the A1 adaptive list. Isolate whether the adaptive choice helps by replaying the same tool results under the fixed plan and by swapping them with structure-matched placebo diagnostics. If A1 gives a reliable positive paired signal, remove either Decision Memory, Scientific Memory, the physical-response diagnostics or the qualification information one at a time. Use a two-call self-review arm with matched token allowance to isolate additional inference. Carry only effects that survive the shared-state or short-window comparison into the longer trajectory.

The archived-state preview and mocked closed-loop tests establish the acquisition boundary and recovery logic. A measured A1 advantage and the value of particular tools require contemporaneous B32 refits against P1 and H1.

## 42030 首个真实工具循环

A1 seed 157 从共同 L333 状态提交规划，完成一次规则内的格式修复，随后自主选择候选区域检索、模型响应分析和严格条件对检索。宿主另提供统一学习状态。四份工具回执绑定同一 checkpoint 并进入最终请求。候选区域检索命中 318 行，模型响应分析统计 50 项支持，严格条件对检索统计 7 项支持。最终 B32 须经宿主核验才会揭示标签。首个工具循环可审计，独立工具价值仍需 A1−H1 的匹配实验。 [工具回执汇总](../results/a1_first_live_tools_42030.json)

## 42030 已封存的 L365 比较

截至北京时间 2026 年 12 月 8 日 19:06，A1 有 3/5 个种子完成首轮 B32。每轮均有合格的 Astra/xhigh 规划和最终答卷、审计通过的工具回执、32 个互异 U 行的揭示回执、重训检查点和科学反馈。表内各行的 A1、H1、N0 共享 L333 检查点和有序 L/U 划分。指标为开发 NRMSE，越低越好。 [配对与工具回执](../results/a1_sealed_rounds_42030.json)

| Seed | A1 | H1 | N0 | Agent 选择的工具及支持 |
|---|---:|---:|---:|---|
| 887 | 0.522605 | 0.635839 | 0.522391 | 模型响应 PE/EA 76 对（展示 24，含实测 3）；样品体积 17 对（16，2）；覆盖 2,997 行 |
| 2357 | 0.541486 | 0.514944 | 0.573415 | 模型响应 PE/EA 74 对（展示 24，含实测 3）；样品体积 20 对（20，4）；覆盖 2,997 行 |
| 12203 | 0.611237 | 0.605298 | 0.613233 | 模型响应 PE/EA 47 对（展示 20，含实测 2）；Gradient-IVR 的候选支持为 2,997 行 |

响应工具的实测项指展示的两端均已观测且可计算差值的配对。三个 A1 种子均较各自 L333 改善，A1−H1 有 1/3 个配对改善，A1−N0 有 2/3 个配对改善。887 相对 N0 高 0.000214，12203 相对 N0 低 0.001996。12203 的首稿规划遭宿主拒绝，修复后完成重训。887 的第 1 轮恢复了原请求绑定，后续规划修复仍未通过输出结构校验。快照时 A1 尚无后续轮次封存，这些配对支持单步比较。 [配对与校验状态](../results/a1_sealed_rounds_42030.json)

seed 2357 和 12203 随后各封存两轮至 L397。第二批使用了首批真实观测反馈。seed 2357 的 A1、H1、P1、N0、H2 开发 NRMSE 依次为 0.516943、0.512333、0.531418、0.490457、0.567749。seed 12203 的对应结果为 0.589489、0.577551、0.550330、0.608348、0.620752。两个 A1−H1 配对中，H1 的误差分别低 0.004611 和 0.011937。 [逐轮封存结果](../results/42030_paid_trajectories_verified.json)
