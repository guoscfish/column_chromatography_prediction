# 数值工具资格

| 工具 | 裁决 | 证据和使用条件 |
|---|---|---|
| Current-U Gradient-IVR | **Go，作为既有数值基线** | 保留有序 L/U、固定尺度、checkpoint、共享 sketch 和联合 B32 校验。返回期望代理风险减量、证据范围和成本。 |
| IVR 概率可信度 | **Hold** | R0 的 80% 区间历史覆盖率为 99.62%，缩小范围的规则缺少跨行条件预测增益。模型概率不得作为 Agent 事实。 |
| 高维 CountSketch | **Revise** | 两个子池上的核误差下降，512 维对原代理选择近似已好。增维须先证明全池排序或真实收益有变化。 |
| 相对精度 0.25 / 4 | **Hold** | L333 全池选点发生变化，L525 近乎不变。没有稳定的独立校准增益证据。 |
| Training-aware loss contrast | **Hold，两个首批重训已完成** | 相对 Current-U，L333 终点恶化 0.04828，历史 L525 终点改善 0.03935。N1 晋级仍需要真实连续重训和跨种子证据。 |
| 严格条件响应采集 | **Hold** | 原状态可用的样量匹配批次为零。在固定合同下等待目标支持。 |

Agent 工具接口可调用 Current-U IVR 读取候选和整批潜在代理风险，并携带实际证据的适用范围。当前没有 N1 通过真实短窗晋级。旧 512 sketch 或替换阈值均需绑实际 checkpoint 与规范 X 支持。[数值基准](NUMERICAL_METHOD_BENCHMARK.md) · [后验资格原结果](../../model_misspecification_scientific_al_20261207/phase1_proxy_reliability/POSTERIOR_REASSESSMENT.md)
