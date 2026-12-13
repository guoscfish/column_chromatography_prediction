# Scientific PureLLM 的 Sol/max 独立轨迹

## 来源

复现对象为原 Task D B 臂 Scientific P0，沿用 `4g-scientific-b32-v1`。GPFS 上的 `purellm_a7/runs/a7-baseline-gpt62-sol-max-l493` 是 12 月 2 日 A7-baseline 的 `pure-llm-a7-baseline-plan-1`，原答格式和提示不同。12 月 11 日的 Sol 短窗由数值轨迹 L429 分叉。两者均不可作为本次 Sol 的前缀。

本次五个 L333 起点逐个绑定原 Task D L333 权重、有序 L/U、首轮 Scientific 消息和验证规则。首发请求只重命名 job_id 以隔离新旧队列。换回原 job_id 后逐字节等于原请求，摘要见 `stage_first.py`。接收方复用原 `scientific_short_window.bound_reply` 的 Sol/max 实际身份校验和 `repair_request` 单次定向修复。只有正式验收的原始顺序 B32 能触发标签揭示。修复不通过时该轨迹停在此前的真实预算，不能接上其他轨迹。新选择不使用验证误差、未知候选标签或测试标签。

## 服务器端

EIAS 目录为 `/1/column_chromatography_prediction/scientific_ivr_overnight_20261213/sol`。沿用 12 日既有软件环境与 GPU 1 的物理 UUID、五 seed 桥接证明和独占锁。旧研究目录只读。出站由独立的 Mac 侧队列负责，服务器不持有 API 凭据或发起 API 调用。以下参数 i 是从 0 开始的源轮号。正式运行应由上级队列核实全组进度及经费后调度。

- `bash run.sh stage all 0` 创建或重验五份冻结首轮请求。
- `bash run.sh smoke all 0` 禁用 CUDA、梯度与训练，用历史 Astra 回执作验证器对照。不能把历史回复绑定到 Sol 的传输身份。五份原提议和 M2 全部复现，包含 12203 的一次历史修复。另在临时目录做过 seed 157 CPU 权重与有序 L/U 的载入和重开测试。见 `smoke.log` 和 `anchor_smoke.log`。
- `bash run.sh accept 157 0` 只验证该 seed 该轮回复，需要时产生修复包。每个 job 的私有文件位于 `outbox/sol-l333-{seed}-r{i}[-repair]`，只使用 `request.json`、`ready.json` 与完整的 `provider_reply.json`。
- `bash run.sh fit 157 0` 包含回复验收，合格时用原 `ScientificTrajectory` 从固定初始化重训至下一节点，写入 M2、已揭示反馈、剩余 U 的新预测和下一次请求。省略旧研究的三轮截止及六轮数值分叉，保留原训练协议。每次只前进一步。重复执行时核验并复用已封存结果，部分训练残留需核查，禁止自动超额重试。
- `bash run.sh verify all 0` 校验各自最长连续封存前缀，检查选择、揭示、依赖的源状态、训练文件、模型和传输证据。仅同步 `receipts/seed_{seed}_L{budget}.json` 和必要的去敏日志。原始提示、回答、观测、理由、私有快照和模型继续留在获授权的位置。

## 本地复算

`python test_analyze.py` 检查阈值、分母、缺失、方向和错误轨迹拒绝。用带 Matplotlib 和中文字体的 Python 运行 `python analyze.py`，或以 `--no-plot` 仅生成表格。输入为本目录 `receipts/` 和 12 日的 `evidence/archives.json`，运行不触发训练或派单。

- `results/nodes.csv` 包含三臂、五 seed、11 个预算。Sol 后继缺少回执时保留空位，断裂前缀之后的节点不计入统计。
- `results/paired.csv` 为 Sol 减 Astra、Sol 减 Current-U IVR 的逐 seed 差。每个预算对应终点 NRMSE、V1/V2 RMSE、R² 以及 L333 到该预算的 normalized AULC。误差和面积差为负表示 Sol 较优，R² 差为正表示 Sol 较优。
- `results/summary.csv` 保留 5 个计划配对和实际分母。`complete_windows.csv` 仅保留 5/5 的窗口。未齐全时，paired 后缀的数字只反映可配对部分，不能解释为五 seed 的均值。完整窗口枚举 5⁵ 个配对重采样的 2.5% 与 97.5% 分位，仅描述经验稳定性。
- `results/leave_one_out.csv` 保留逐个省去一个 seed 的统计，`without_6101.csv` 单列省去 6101 的敏感性。删一分析不参与续跑判断。
- `results/gate.json` 仅复算事先定义的 L333–429 判断。Astra 和 N 的参照均值分别为 0.623281 和 0.646809。五个 seed 必须全部完成，且 Sol 均值不高于 N、也不高于 Astra 的 1.02 倍，即不高于 0.635747。2% 属于资源使用决策，不代表统计等效。图中全组均值只绘制所有五个 seed 都有结果的预算。
