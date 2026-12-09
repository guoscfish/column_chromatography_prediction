# Current-U 条件差值 IVR 的冻结状态筛选

在五 seed 的公共 L333 和 N0 自有 L525 上，用已归档 512 维 q50 梯度完成十次无标签全池比较。L333 使用同一历史 checkpoint 的 CPU 重建 bank，L525 使用原 V3 CUDA bank。每份梯度和公开候选行都核对 checkpoint、split、有序 canonical IDs 和历史 B32 回执。读取的公开字段用于分组，实际新增梯度、训练、真值读取均为零。[计算回执](results/condition_contrast_screen/receipt.json) · [逐状态与候选批次](results/condition_contrast_screen/candidate_receipts.json)

风险目标预先设为 50% 原 Current-U 逐行 q50 方差，25% 同分子、其他记录条件固定的 PE/EA 差值方差，25% 相同口径的上样体积差值方差。两个差值目标只使用当前 U。同一条件级有重复行时先平均其 Jacobian，再对两水平作差。每组差值 Jacobian 的联合先验核平均对角元缩放到原 Current-U 的量级。两个端点仍各占一半权重，原先验、观测噪声及条件贪心保持原定义。用独立直接求解核对混合目标的整批风险，另验证修改 L 和 U 以外的公开条件不会改变选点。[选择代码](condition_contrast_ivr.py) · [数值和数据边界测试](test_condition_contrast_ivr.py)

| 状态 | 当前 U 内 PE/EA 严格差值组 | 上样体积严格差值组 | 与已发布 A0 B32 重叠 | 新 B32 在原 A0 目标的减量，中位数 | 原 A0 B32 在混合目标的减量，中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| L333，五 seed | 5,508–5,546 | 1,878–1,916 | 0–3 / 32 | 80.2% | 76.3% |
| N0 自有 L525，五 seed | 4,877–4,917 | 1,643–1,685 | 3–9 / 32 | 71.7% | 64.8% |

减量比例分别以各目标自己的贪心减量为分母。十个混合 B32 在原 A0 目标下保留 67.9%–81.8% 的减量。PE/EA 差值缩放乘数为 0.82–0.92，上样体积为 5,984–20,526，体现原模型的上样体积梯度差值已经非常微弱。这个放大系数由等迹目标产生，不能解读为增加同类标签会改善模型对该轴的响应。实际试验需要同时看 Combined NRMSE 和严格差值误差，才能判断目标改变是否值得。十个状态共 93.07 秒 CPU 墙钟，包含两种贪心和两次交叉目标重放，混合贪心单次为 1.84–2.09 秒；严格配对预处理另计入总时间。[原始配对结果](results/condition_contrast_screen/per_state.csv) · [筛选入口](audit_condition_contrast_ivr.py)

## 限制放大后的机制检验

根据十状态的无标签结果，为待重训的候选将对比组 Jacobian 缩放系数限制为 8，名义目标权重仍为 0.5、0.25、0.25。Seed 157 的 L333 和 L525 上，已发布 A0 的 B32 分别重叠 24/32、26/32，原 A0 代理目标减量保留 100.13%、99.54%。上样体积只占加权先验风险迹的约 0.000053%、0.000060%，因此 8 倍上限版本的机制基本是 Current-U 行风险加严格 PE/EA 差值风险。另存两个状态的可复现结果，避免将上限版本与十状态等迹版本合并。该筛选未揭示标签，真实收益待同状态重训验证。[上限版本逐状态结果](results/condition_contrast_capped_screen/per_state.csv) · [上限版本回执](results/condition_contrast_capped_screen/receipt.json)
