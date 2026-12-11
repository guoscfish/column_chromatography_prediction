# Light State 与控制器决策契约

`lmabo-light-v1` 在一次 B32 采集前构建。`lmabo-controller-v1` 只返回整批策略 `S` 或 `N`。专家随后各自按照冻结协议负责 B32 选样和揭示。策略控制器输入是 `LightState.features`，内部绑定与逐行工件留在本地。

## 输入边界与可复算字段

| 提示字段 | 定义和来源 |
|---|---|
| `budget` | 当前 `L`、计划终点、剩余整轮数以及固定 B32。预算起点 L333，最大 L1485。L429–493 短窗可显式使用 L493 作为计划终点。 |
| `support` | 有序当前 L/U 的长度、已标注 canonical molecule 和记录条件组合的去重数、U 中分子或完整条件组合已见于 L 的行比例。条件组合顺序采用 `PE/EA`、`Density g/ml`、`V/ul`、`loading solvent`、`Volume of loading solvent/ul`。 |
| `policy_history` | 已执行 S/N 的总次数、最近一次策略和 Scientific 本轮资格。发生 S→N 后或从 N-origin 进入 S 前需要当前状态的科学恢复准入回执。 |
| `model.endpoint` | 当前 U 的 V1/V2 q50 分布分别除以同 seed 冻结 L333 endpoint scale。报告全池中位数、nearest-rank p90、最高 `ceil(0.1 * |U|)` 行中的中位数，以及有完整 q10/q90 时的 predicted span 分布。Predicted span 表示模型预测分位区间宽度。 |
| `model.geometry` | 可空。当前状态已有且已准入的化学与 latent 距离 p90、gradient norm 中位数和 effective rank。梯度统计要求已准入同状态 bank 的 SHA-256。Light State 构建器只转交预先计算且绑定的摘要，提取成本归原 run。 |
| `scientific` | 可空。来自已准入 M2/已揭示反馈工件的支持、矛盾和待检验计数，以及同分子严格条件对的已观测/可用计数。仅预测的条件响应分别提供 V1/V2 绝对差中位数，单位 mL。轴沿用 `EA_fraction`、`V/ul`、`Volume of loading solvent/ul`。既有严格 `V/ul` 对在密度固定时对应由 `Density g/ml × V/ul` 定义的加载量变化，加载溶剂体积使用独立轴。 |
| `feedback.recent` | 最多三批连续已揭示 B32。对比确实在选择时使用的 q50 与测量值，逐端点汇总 `(q50 - measurement) / L333 scale` 的中位数、有符号方向、绝对值中位数和绝对值≥1 的比例。在采集前 q50 至少为一个冻结尺度的区域中额外记录样本数和绝对残差中位数。每批的预算和来源策略用于检查残差持续性。统计条件是已经选择的行，直接比较会受采集选择偏差影响。 |

`Binding` 记录 seed、预算、checkpoint、ordered L/U、训练合同、物理 GPU/环境、角色映射的哈希和两个冻结尺度。哈希序列化和现有 acquisition runner 的 `stable_hash` 一致。角色映射哈希针对读取后规范化的 `sample_id -> role` 映射计算，独立于历史 CSV 文件本身的 SHA-256。准入层仍须验证原 CSV 文件、fit 和来源回执。

`build_light_state` 要求角色映射完整，公共元数据恰等于角色 `l0 ∪ u0`，预测恰等于当前 U，历史反馈的预测和测量记录按顺序等于当前 L 的最近已揭示后缀。前瞻模式另外要求 2,997 行 U0、416 行 development validation 和 417 行封存 test 的真实角色规模。validation/test 角色仅用于拒绝越权明细，摘要接口没有标签文件或预测评估文件入口。逐行预测、已揭示反馈、回执与摘要来源均散列绑定；未准入的诊断使用 `null`。`PriorBatch`、`ScienceSummary`、`GeometrySummary` 和 `TransitionQualification` 的内容须由各自的工件准入层核验。这些 Python 类型提供状态一致性边界，生产运行仍需要底层标签访问控制及 GPFS 回执校验。

Scientific 资格引用 `TransitionQualification`，必须与当前完整 `Binding` 一致。该引用由后续运行合同准入，覆盖 switched A7 业务合同、M2 和分叉沿革、环境与 provider 路由；mock 转换工件仅可用于 mock。连续 S 的已验证入口仍沿用原科学运行器。已有梯度统计缺失时不提取 bank 借给默认控制器。Numerical Evidence State、Full Proposal State 与 Dev-feedback 属于独立、未运行的扩展。

## 策略规则与结构校验

- `Fixed-IVR` 固定 N，`Fixed-Scientific` 固定 S，`Fixed-Switch` 从 L525 起固定 N。
- `Random-Policy` 以冻结 salt 与当前 `Binding` 的 SHA-256 首个十六进制位获得确定性的 0.5 抽取。保持同状态重跑一致，不依赖摘要文字、训练结果或模型回复。
- `Budget-Policy` 以已发表 Task D 短窗的 L429 为早期证据边界，L429 前选 S，从 L429 起选 N。该规则没有用新增反事实结果训练。
- `Feedback-Policy` 默认沿用 `Budget-Policy`。若 M2 有矛盾或待检验假设、有可用严格条件对，且相同端点在最近两批 selected-row 反馈中绝对归一化残差的中位数均 ≥1，则选 S。
- 当 S 资格缺失时，要求固定执行 S 的对照记录 `INELIGIBLE`；适应性策略可记录 `ELIGIBILITY_FALLBACK`。LLM 跳过 S/N 选择请求。两臂比较要求 S/N 同时可执行。
- `LLM-Policy` 要求五个字段 `selected_strategy`、`state_evidence`、`expected_advantage`、`risk`、`reconsideration_condition`。事实必须引用给定状态中的标量路径，数组可按下标引用，并复制该标量的原始 JSON 值。校验精确字段集、重复字段、事实值、策略资格、文字长度和实验 ID 格式。科学解释作为研究记录保留，数值核验由程序执行。

同一 state 同一 policy 只发布一次决策，包含 state/版本、结果和内容 SHA-256。写入前按分叉 checkpoint 和 L/U 加锁，所有文件使用临时文件原子替换。路径键保持同一 fit 的摘要和版本漂移可检测。`DecisionLedger.require_frozen_panel` 在开始反事实采集、揭示或拟合前要求整套对照与控制器回执，`read_outcomes` 在调用结果读取函数前执行同一检查。前瞻、历史探索和 mock 在不同 lane 审计。历史探索的结果不得被重命名为盲前瞻。

## 传输与复现

传输通过注入的 `send(request, attempt_key)` / `recover(request, attempt_key)` 接口实现，仓库内本版只用 mock 验证，生产路由、费用授权和 SSE 验收待预检。预先持久化原始请求和每个 attempt key。明确许可重发的 `RetryableTransportError` 最多新增一次同内容传输，并单独记账。不确定是否已发送的 attempt 只按原 key 恢复，等待解析期间保留 `UNRESOLVED_TRANSPORT` 回执。非法回复或明确的传输耗尽写入 `ENGINEERING_FALLBACK` 并选 N；此回退是运行保护，单列其发生率和收益。

```bash
python -m pytest -q research/lmabo_adaptive_acquisition_20261209/test_controller.py
```
