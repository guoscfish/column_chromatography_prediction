# Scientific PureLLM 状态切换

`4g-scientific-b32-switch-v1` 是本研究的 M2 接续版本。S 沿用 Task D 原提示、A7 候选包、M2、解析、证据校验、修复范围与完整 B32。N 沿用 V4 Current-U Gradient-IVR。12 月 11 日，Task D 数值来源的五个 L429 状态全部经 GPT-6.2 Sol/max 完成真实 Scientific 接续。两批 B32 均通过冻结科学校验，L461 与 L493 拟合均已封存。 [运行记录](RUN_20261211.md) · [短窗结果](PHASE0_COUNTERFACTUAL_RESULTS.md)

| 路径 | 科学状态处理 | 资格 |
|---|---|---|
| S → S | 原 A7/M2 和原 Scientific Prompt，保留原假设版本和各轮计划 | Task D 与 12 月 6 日 A1 已实际运行 |
| S → N | N 生成完整 B32；固定有序揭示；保留现有 S 计划和假设，N 反馈记录使用真实采集前 q50 与已揭示 V1/V2 | L525 历史和新版 Scientific 来源均有真实分叉，切换适配器为 mock |
| N → N | 每轮独立按实际 checkpoint 和有序 L/U 验证梯度 bank，继续累计同臂观测 | 数值连续运行已有归档，研究内适配器为 mock |
| S → N → S | 原 S 计划保持原样。把 N 产生的最新 O 行加入常规 M2 反馈并在出站包标记采集来源。S 可用这些观测提交新的可校验假设更新 | 通过 mock，真实往返为 NOT_RUN |
| N-origin → S | 从共同 L333 起按顺序重放 N 的已揭示选择回执，首次 S 使用当前真实 O/U 和最新 N 反馈。假设库为空 | 五个起点各完成两轮 Sol/max Scientific 并封存至 L493 |

`scientific_switch.advance_numeric` 在读取观测前验证 seed、预算、源和目标 checkpoint 文件、初始化、顺序 L/U、B32 出站选择、揭示引用、已冻结的 `u0` 访问事件、当前 U 参考、梯度 bank 与采集前预测散列。其读数由宿主提供，只接收已通过验证的 B32 ID，返回同臂已合法揭示的两个端点。候选重建沿用 Task D 的 gzip 输入格式，独立校验文件摘要、目标拟合回执和剩余 U 原顺序。转换在新分支目录原子封存。等值恢复使用既有转换回执；其他分支、模型或工件摘要会拒绝复用。宿主负责外部训练合同、数据角色以及运行环境资格。

旧版 M2 硬性要求所有物理轮都有对应记录。适配器对 N 轮写入最小记账条目，保存来源 checkpoint、真实有序 B32 和选取、揭示、预测、梯度工件摘要。该条目的 `plan_sha256` 字段承载数值回执摘要以兼容旧版 M2 结构，条目只有真实样本身份，无逐点科学理由、反馈解读、联合复核或假设更新。既有假设保留其上次科学评估及证据状态。相同观测可被后续通过验证的 S 计划用作新证据。完整原 S 推理留在原回执和 M2 记录中。

首次或再次进入 S 时，原 Scientific Prompt 字节保持一致。用户包增加版本化的 `acquisition_provenance`，只包含可见 O 别名、采集轮次、N 来源和上次真实 S 反馈解读。N 反馈继续使用原 A7/M2 的 `latest_feedback_ids`，原校验依旧要求准确引用。反馈残差来自所采样本，适用于局部科学推理。新 Scientific 网关为指定 N-origin 短窗核验独立 schema、请求散列、Sol/max 身份、完整 SSE 和费用回执。已通过 Task D 训练桥接的设备按原科学验收程序执行 B32 揭示及重训。该资格覆盖本次 N-origin 入口，保留过往 S 假设的真实往返仍待验证。 [Scientific 出站与结算](SCIENTIFIC_SOL_ROUTE.md)

## 已有入口与 GPFS 工件

- 原 Task D B 即 Scientific，A 即 Current-U IVR。原根目录为 `/1/column_chromatography_prediction/llm_numerical_overnight_20261205/task_d`。状态为 `phase_D/rounds/{A,B}-<seed>/round_03`，前序三个物理轮位于同一轨迹。正式归档 GPU UUID 为 `GPU-a610f2f9-1387-88fd-7e51-e701958157aa`。
- A1 的 S-origin 前缀位于 GPFS 项目根下 `llm_numerical_revision_stagewise_20261206/a/pure/rounds/B-<seed>/round_{03,04,05}`。历史 `continuation.read_origin`、`build_snapshot` 已实现原 B 路径校验。复用时保留原答卷、实际 B32、M2、训练、物理设备与恢复回执的绑定。
- Task D A 未输出 L365、L397、L429 的完整 U 候选包。原拟合模型目录下的 `model/predictions.csv.gz` 是开发集预测。N 的三轮 `selected_predictions.npy` 与 reveal 记录完整，已通过 [GPFS 核验](GPFS_ADMISSION.md)。
- `restore_numeric_origin` 从共同 L333 科学包提取原始 O 和候选的公开元数据，逐轮核验原 Task D A 的三个数值转移，按已揭示的 B32 拼接真实 q50 反馈。只使用一次最终有序 U 预测输入，在 L429 构建候选包和空假设库。归档核验条目、三轮工件摘要和最终预测数据与 checkpoint/U 的绑定均进入恢复状态摘要。中间轮无需重新提取全 U 预测。该入口已用于五个真实 N-origin 状态的暂存。 [暂存回执](evidence/n_origin_scientific_staging_20261211.json)
- 最新 Scientific 项目的 P1/H1 更改提示与调用结构，H1 还增加了数值摘要。交接研究的 “双向分叉” 报告仅汇总科学来源向 N 的实测结果，反向分叉尚缺。两项研究均未提供 Task D N-origin S 回执。 [双向分叉证据](../model_misspecification_scientific_al_20261207/phase3_state_dependence/BIDIRECTIONAL_BRANCH_RESULTS.md) · [P0/P1/H1 提示及调用比较](../scientific_active_learning_agent_20261207/track_b_purellm/PROMPT_VERSION_COMPARISON.md)

```bash
python -m pytest -q research/lmabo_adaptive_acquisition_20261209/test_scientific_switch.py \
  research/llm_numerical_overnight_20261205/test_llm_protocol.py \
  studies/active_learning/pure_llm_v3_20261124/tests
```

## N-origin 的实际出站前置步骤

1. 用 Task D 原 B 轮 0 科学包作为共同原点，核对该包与 A 轮 0 的 checkpoint、有序 L/U 和 seed。按已核验的 A 臂升到 L429 的顺序恢复三批数值证据。每批由宿主提供与历史 reveal 一致的两端点读数。
2. 在已取得 Task D 严格桥接资格且持有物理锁的 GPU 上，用 L429 已归档 checkpoint 进行一次当前 U 的推理。调用既有 `load_model` 与 `cuda.predict`，记录 `checkpoint_sha256`、`ordered_u_sha256`、`predictions_sha256`，保存原 Task D 的 gzip CSV 列序。用 `restore_numeric_origin` 与 `stage_scientific` 构造一次完整的科学请求候选。
3. 使用本研究的 Scientific 网关接受 `4g-scientific-b32-switch-v1`，同步校验 Sol/max、固定逻辑槽、科学提示 SHA、切换来源摘要、请求 SHA、完整 SSE 与原定向修复。历史 Astra/xhigh 对照和 Light 的合成路由探针各自保留原回执。 [Scientific 网关](live_scientific.py) · [实际短窗入口](scientific_short_window.py)
