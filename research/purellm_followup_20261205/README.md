# PureLLM 补充实验资格与协议

两个方向各有独立的证据、预算和推进条件。2026-12-05 完成归档核验与代码审计，本阶段新增付费 API 调用和模型训练均为零。

| 方向 | 本阶段发现 | 申请预算 |
| --- | --- | --- |
| Task A 旧 Prompt 消融 | 已从出站 payload 恢复常规旧版和新版完整 System。当前解码器拒绝 27 份可解析的旧原始主答。正式运行需双臂共享的兼容层和离线资格回执 | 约 50–52 gateway 单位，拟封顶 112 单位。50 次拟合，另有至多 45 次信息价值评分的梯度提取 |
| Task B 分阶段主动学习 | 五个真实旧 L525 checkpoint 可复用，留待核准后做旧权重对目标 A100 的专门推理检查。同卡控制可回放原历史九批 | 零新增 LLM 调用。推荐 180 次拟合，含必要桥接至多 190 次，约 9.5–13.0 GPU·小时，另计资格、诊断和 I/O |

- [Task A 逐字段 diff、启动门槛与预算](task_a_prompt_ablation.md) · [实发 System 逐行 diff](outbound_systems.diff) · [离线复核程序](verify_outbound_systems.py)
- [Task B checkpoint 与代码审计、四臂协议和推进阈值](task_b_stagewise_active_learning.md) · [五 seed 交接证据](stagewise_anchor_evidence.json)
- [既有新旧 PureLLM 审计](../purellm_protocol_value_audit_20261205/README.md)
