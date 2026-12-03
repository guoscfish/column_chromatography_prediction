# PureLLM A7 Baseline 协议

`A7-baseline` 使用整个当前待测池 U 和全部已测行。L333 拟合的两端点尺度 `sigma_V1`、`sigma_V2` 在该 seed 的全轨迹固定。目标是降低重训后的组合 NRMSE，其定义为 `sqrt(((RMSE_V1/sigma_V1)^2 + (RMSE_V2/sigma_V2)^2)/2)`。模型独立选择按顺序排列的 32 个候选，主机核对其资格和引用事实。主机不按科学价值为候选排名。逐点笔记、证据和假设均按需提供。 [英文主 Prompt](PROMPT_PURE_LLM_BASELINE.md) · [组合 NRMSE 实现](../../../src/qgeognn_al/evaluation/point.py)

模型输入将两个角色的固定列名和单位放在数据前。数值型实验条件只在能精确恢复原值时用 JSON 数字表示。预测、非本轮最新的历史误差、描述符和相似度沿用旧 A7 的显示精度，分位数和端点预测的真实交叉仍保留。测量、实验条件和 M2 反馈使用原始精度。`latest_feedback_ids` 指回观测表中相同的测量和采样时反馈值，相同的假设原始命题与当前命题只显示一次。假设的状态、版本、支持证据、反例和上一轮反馈解读照常传入。下例是合成的 R1 请求节选，省略其余分子、行和元数据。

```json
{
  "wire_schema": "a7_baseline_grouped_v1",
  "feature_precision": 3,
  "crossing_guard": true,
  "round": 1,
  "selection_count": 32,
  "initial_L333_scales_ml": {"V1": 10.0, "V2": 20.0},
  "condition_columns": ["PE/EA", "density", "sample_volume", "loading_solvent",
                        "loading_solvent_volume", "flow", "reagent_index"],
  "condition_units": {"density": "g/mL", "sample_volume": "uL",
                      "loading_solvent_volume": "uL", "flow": "mL/min"},
  "numeric_condition_strings": ["density", "sample_volume", "loading_solvent_volume", "flow"],
  "condition_constants": {"column_specs": "Silica-CS 4g"},
  "reagent_columns": ["CAS", "name", "purity_raw", "purity_fraction", "purity_kind"],
  "reagents": [["64-17-5", "Ethanol", "99%", 0.99, "numeric_percent"]],
  "table_columns": {
    "observed": ["id", "conditions", "V1_ml", "V2_ml", "record_kind",
                 "premeasurement_prediction_V1_ml", "premeasurement_prediction_V2_ml",
                 "premeasurement_error_V1_ml", "premeasurement_error_V2_ml",
                 "acquisition_round", "historical_abs_error_ml", "condition_novelty",
                 "molecule_novelty", "max_similarity_to_observed", "loading_amount_mg"],
    "candidates": ["id", "conditions", "pred_V1_q10_ml", "pred_V1_q50_ml", "pred_V1_q90_ml",
                   "pred_V2_q10_ml", "pred_V2_q50_ml", "pred_V2_q90_ml",
                   "V1_quantile_width_ml", "V2_quantile_width_ml", "condition_novelty",
                   "molecule_novelty", "max_similarity_to_observed", "loading_amount_mg"]
  },
  "molecules": {
    "M-0001": {
      "smiles": "CCO",
      "observed": [["O-0101", ["1/1", 0.789, 100, "DCM", 200, 10, 0], 12.0, 28.0,
                    "acquired_with_premeasurement_prediction", 11.0, 29.0, -1.0, 1.0,
                    0, 1.0, 0, 0, 1.0, 78.9]],
      "candidates": [["C-0001", ["1/1", 0.789, 100, "DCM", 200, 5, 0],
                      10.0, 12.5, 15.0, 24.0, 28.5, 33.0, 5.0, 9.0, 0.0, 0.0, 1.0, 78.9]]
    }
  },
  "memory": {
    "mode": "M2",
    "latest_feedback_ids": ["O-0101"],
    "previous_feedback_interpretation": "",
    "hypotheses": [],
    "archived_hypotheses": []
  }
}
```

主回复必须包含 `candidate_ids` 和简短的 `batch_reason`。可选 `notes` 只关联已选候选。这里 `C-0001` 和 `O-0101` 仅改变物理流速，QGeoGNN 的输入相同，因此用 `model_repeat` 表达检查标签一致性的目的。下例的其余 ID 来自示例中省略的待测行。

```json
{
  "candidate_ids": [
    "C-0001", "C-0002", "C-0003", "C-0004", "C-0005", "C-0006", "C-0007", "C-0008",
    "C-0009", "C-0010", "C-0011", "C-0012", "C-0013", "C-0014", "C-0015", "C-0016",
    "C-0017", "C-0018", "C-0019", "C-0020", "C-0021", "C-0022", "C-0023", "C-0024",
    "C-0025", "C-0026", "C-0027", "C-0028", "C-0029", "C-0030", "C-0031", "C-0032"
  ],
  "batch_reason": "Expand coverage across eluent and loading settings and check label consistency at one shared model input.",
  "notes": [
    {
      "candidate_id": "C-0001",
      "purpose": "Check whether elution labels agree when the model inputs match but recorded flow differs.",
      "evidence": [{"id": "O-0101", "use": "model_repeat"}]
    }
  ]
}
```

若首答误将上例标成装载溶剂体积单因素，程序给出实际差异 `flow` 与原候选、原目的。模型可按请求保留此点并重述其用途，或在被授权重评的槽内自行换点。局部补丁使用从 0 起计的 `slot`。可重评槽须显式返回 `purpose` 和 `evidence`，撤回时用空字符串和空数组。只补指定字段和缺失候选，保持未授权槽的原顺序。下例修复第一个槽并同步更新批次理由，实际使用时复制请求中的 `repair_id`。

```json
{
  "repair_id": "0123456789abcdef0123",
  "slots": [
    {
      "slot": 0,
      "candidate_id": "C-0001",
      "purpose": "Check label consistency across recorded flow rates at identical model inputs.",
      "evidence": [{"id": "O-0101", "use": "model_repeat"}]
    }
  ],
  "batch_reason": "Expand represented condition coverage and include one check of label consistency."
}
```

如果原点没有独立价值，可以把上例的槽 0 改成同一待测池内尚未选的 ID，例如 C-0041，并返回该点的目的和证据，或用空字符串和空数组表明未附逐点论证。未授权的其余 31 点保持原位。程序可归并完全相同的证据条目，或将仅因重复 ID 超长的列表归并到原有的 32 个不同 ID。已绑定的笔记格式错误及批次理由格式错误走锁点补丁。若整份答卷无法局部解析或存在超过 32 个不同候选，则请求整批重答。

局部纠错 Prompt 随后附带原 ID、目的、错误和程序查得的事实，以及允许编辑、重评或换点的槽位。

```text
Return one JSON patch for the supplied repair_id. Supply exactly the listed
zero-based slots in slots. Each entry has slot and may set candidate_id, purpose,
evidence and hypothesis_id. Only replace_candidate_slots may choose a different
candidate, from the full eligible pool. In reconsider_slots explicitly supply
purpose and evidence, even when withdrawing them with "" and []. Reassess whether
the original candidate still helps the prediction goal. Unspecified fields remain
as they were when the candidate stays. A new candidate starts without the old
purpose, hypothesis or evidence. Supply append only for the requested missing
choices, using the same fields without slot. Return the listed plan_fields and
nothing else. Review the batch_reason when it is listed. Do not reorder or edit
any other choice.
```

完整重答 Prompt 如下。

```text
The previous response cannot be repaired locally. Use the same complete
state and return a new plan in the main response format. Select the entire batch.
```

正常路径保存原始请求及回复、校验决定和最终接受方案。程序用完整的主机记录核对结构化证据。自由文本中的机理解释和预期收益仍由模型判断。所示离线 `stage` 命令只生成请求，使用既有历史工件和该 seed 的初始 L333 尺度。正式 GPU 配置要独立生成运行契约和授权。 [正式配置](../pure_llm_v3_a7_gpu_20261124/execution_gpt62_astra_xhigh_a7_baseline.json)

```sh
python -m studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.runner stage \
  --seed 157 --round 0 --arm A7-baseline --out /tmp/a7-baseline-seed-157-r00
```

离线验证覆盖五个 seed `157、887、2357、6101、12203` 的 R0 和既有 R1 状态。R0 每包含 333 条已测和 2,997 条待测，R1 每包含 365 条已测和 2,965 条待测，32 条最新反馈可按 ID 精确恢复。用 180 份归档请求的可见数据验证固定表头与 M2 的编码和解码。五个 R0 的新版数据包约 416–424 KB，旧版实发压缩包约 346–365 KB。新版把逐行字段位置固定下来，因此数据包变大，简化发生在 Prompt 和模型答卷。实际中转站能否稳定处理这些请求，以及选点能否改善组合 NRMSE，留待正式试验验证。

后续使用独立的 `a7-baseline-gpt62-astra-xhigh` 运行目录，让五个 seed 均从原有各自的 L333 开始，使用空 M2。R1 离线验证用的是历史输入状态，正式实验的后续状态由新版自己选点产生。
