# PureLLM A7 baseline 重跑记录

2026-12-02 的阶段一使用五个 seed（157、887、2357、6101、12203），从各自的 L333 开始，每次选择 32 个候选。Astra/xhigh 的五个 seed 均训练到 L493。25 个批次中，24 个首次回复通过校验，另一个批次经过一次修正，替换了两个候选。五个 seed 在 L493 的验证集 combined normalized RMSE 均值为 0.652499，样本标准差为 0.142268。L333–L493 的验证曲线 AULC 均值为 0.690353。

| 本地归档 | 物理请求 | 完整回复 | 已接受并训练的批次 | 最终标签预算 |
| --- | ---: | ---: | ---: | --- |
| [Astra/xhigh](astra_xhigh_l493/) | 26 | 26 | 25 | 五个 seed 均为 L493 |
| [早期 Sol/max 尝试](sol_max_l493/) | 7 | 2 | 0 | 五个 seed 均为 L333 |

Sol/max 的五次流式传输失败均记录为 `sse_frame_error`。其目录名中的 L493 表示原计划目标。

## 网关计量

| 运行 | 已匹配请求 | 总 quota | 每单位 quota | 计量单位合计 | 计费输入 token | 计费输出 token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Astra/xhigh | 26 | 11,797,949 | 500,000 | 23.595898 | 6,545,235 | 214,361 |
| Sol/max | 7 | 810,685 | 500,000 | 1.621370 | 1,757,708 | 53,801 |

计量单位合计等于总 quota 除以每单位 quota。Astra/xhigh 的记录按请求标识匹配。Sol/max 使用时间、模型和用量匹配。失败请求的计费输入、输出与 quota 按对应网关记录保留。两次运行逐条汇总的 quota、计费输入和计费输出均与网关汇总一致。

## 文件

- `requests_and_replies.jsonl.gz` 每行对应一次物理请求，按 seed、轮次、逻辑请求及物理重试顺序排列。记录保存完整请求 payload、模型回复正文、数据与模型状态的绑定哈希、该次请求匹配的网关 quota、计费输入与输出 token、匹配依据及失败码。成功回复的正文已逐次与供应商原始输出比对。
- `validation_status.json` 包含各 seed 的验证曲线、每批训练、选点与修正记录，以及阶段完成状态。
- `model_identity.json` 记录请求与服务端返回的模型身份。`metering_summary.json` 汇总已匹配的网关 quota、每计量单位的 quota 和计费输入与输出 token。
- [stage1_comparison.json](astra_xhigh_l493/stage1_comparison.json) 给出每个预算下的配对 seed、历史策略对照和运行统计。

`payload_sha256` 按仓库 `pure_llm_v3.records.digest` 的确定性 JSON 序列化计算。`raw_response_sha256` 对应供应商完整响应对象。发布的记录保留研究回复正文，省略账户与中继元数据。可在此目录执行 `shasum -a 256 -c SPOOL_SHA256SUMS` 核验本地导出的九个数据文件。
