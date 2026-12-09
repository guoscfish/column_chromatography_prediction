# 数据与评价审计

## 可复算的行和输入重合

按五个正式 split 投影 canonical 的 X、角色与 ID，不解码测试响应。每 seed 为 333 初始标签、2,997 合法候选、416 开发、417 封存。源码按 canonical SMILES 复用分子图和描述符。模型签名使用 canonical SMILES、实际 float32 洗脱剂描述向量、上样溶剂、float32 上样量、上样溶剂体积。完整记录签名另挂接 CAS、纯度、柱规格、密度、样品体积和流速，以记录的 EA 份额固定洗脱条件。

| 交叉支持 | 第二集合有同分子的行数 | 第二集合有同模型签名的行数 | 第二集合有同记录条件的行数 |
|---|---:|---:|---:|
| L333 → 开发 | 320–356 / 416 | 3–5 | 0–1 |
| Outer train → 开发 | 416 / 416，每个 seed | 37–59 | 3–7 |
| L333 → 封存 | 328–340 / 417 | 4–8 | 0–2 |
| Outer train → 封存 | 417 / 417，每个 seed | 48–57 | 3–8 |

Outer 包括初始有标和可采候选，表中 overlap 表示潜在可达支持。不同 seed 的开发行两两交 28–48，开发并集 1,708 行，封存并集 1,736 行。封存并集中 623 行在另一个正式 split 属于开发，509 行属于另一个 L333。跨 seed 角色身份是一项历史支持事实。当前测试封存按原 seed 和运行合同执行，正式独立验证需要另立未暴露标签支持。 [逐 seed 重合](results/data/role_signature_overlap.csv) · [跨 seed](results/data/cross_seed_role_overlap.csv)

4,163 行计 217 分子。完整记录条件有 31 个两行重复组。模型签名有 309 个重复组、643 行、364 个同模型签名 pair events，其中 31 个完整记录重复、312 个仅流速不同、21 个仅纯度不同。完整记录重复仍受未记录操作者、柱批次和运行环境约束。流速用于将原始时间换算为标签，在本协议及代码中无单独预测输入，因此在其他输入相同的情况下无法由新增训练标签识别其分行响应。上述计数是 X 的不可区分性核对。流速或纯度对真实标签的效应和噪声下限需另用有真实观测的同条件设计检验。 [逐模型签名对](results/data/model_signature_pairs.csv) · [候选元数据审计](../../studies/active_learning/pure_llm_v3_20261124/DATA_FIELD_AUDIT.md)

## 单位、模型和 checkpoint

- E0 保留历史过滤及重复策略。V1/V2 由原始 t1/t2 与流速换算为 mL，公式为 `t_raw × flow / 1200`。EA fraction 为 `EA / (PE + EA)`。样品体积 `V/ul` 为 30–150 µL，乘记录密度得到约 30–327.3 mg 的上样量输入。上样溶剂体积独立为 200–2,000 µL。 [数据与单位](../../studies/active_learning/4g_single_factor_response_20261123/DATA_AUDIT.md) · [输入实现](../../src/qgeognn_al/data.py)
- V2 为 458,952 参数的五层节点 GNN，四次有效边更新、128 维图表示。洗脱剂描述在 backbone 与条件补充分支分占位置，上样溶剂用 4 维类别嵌入，上样量和上样溶剂体积以 outer-X MinMax 归一化后进入补充分支，分支输出加至图表示并接六输出 ReLU head。原始数值尺度、条件分支和目标归一化属于不同层。 [实际模型](../../src/qgeognn_al/models/qgeognn_v2.py) · [类型化条件](../../src/qgeognn_al/schemas/conditions.py) · [AL 预处理](../../src/qgeognn_al/active_learning_v2/runner.py)
- V1/V2 各由 q10/q90 pinball、q50 MSE 和两项交叉惩罚构成联合优化。开发 combined NRMSE 为 `sqrt(0.5 × [(RMSE_V1/σ1)²+(RMSE_V2/σ2)²])`，σ 来自每 seed 的 L333 总体 SD。拟合原训练 RNG 为 seed+3,000,017，固定初始化 seed+2,000,003，Adam 0.001，batch 2048，最多 1,000 epoch，100 epoch 未改善早停。相同 416 行按开发 combined NRMSE 选择 checkpoint，随后也用于概率诊断、条件响应和方法选择。开发结论是探索性的，决策策略的部署输入限于当前状态、公开协变量和已观测反馈。 [损失](../../src/qgeognn_al/model.py) · [旧 CUDA 训练与兼容说明](../../studies/active_learning/numerical_al_v2_20261127/PROTOCOL_COMPATIBILITY.md)
- 历史 RTX 3090/A100、GPU0/GPU1/V3 GPU 与软件差异按各研究的资格范围使用。V4 Random L685 五 seed 回放权重一致，Task B 两个 L525 起点组开发预测资格通过。单状态前向或训练 replay 无法覆盖不同优化状态、设备或软件组合。相同数据的非确定性噪声水平及 warm-start 初始化差异还需单因素重复训练。 [V4 硬件](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/HARDWARE_COMPATIBILITY.md) · [Task B 目标卡](../llm_numerical_overnight_20261205/TASK_B_RUN.md)

## Current-U 与固定开发参考

用 V2 15 个首段批次回执和 V3 封存各 seed 后缀重建 180 个有序 B32，逐轮核对实际批次在当时 U 中且无重复。五 seed 中位数下，开发行的「分子 × EA × 上样溶剂」在候选池中有匹配的比例从 L333 的 89.9% 下降到 L525 88.2%、L813 81.5%、L1229 72.1%、L1485 61.8%。对应离散 TV 相对最初 U 在 L525、813、1229、1485 为 0.058、0.117、0.177、0.223。与开发集比较时，分子边际 TV 从 0.304 到 0.336，EA TV 从 0.062 到 0.070。精确联合键的 TV 较大，反映高基数离散分箱、有限开发支持和联合比例变化；它不能直接解释误差损失。固定参考的后验方向权重还取决于 Jacobian 和已观测协方差。 [逐状态协变量](results/data/current_u_shift.csv) · [原参考矩分析](../../studies/active_learning/numerical_al_v4_method_improvement_20261202/FIXED_REFERENCE_IVR_MECHANISM.md)

冻结 AULC 使用实际不单调曲线，以梯形面积除窗口宽度。首次达到指定误差在 B32 网格读数，未达保留右删失。相同 seed 的不同策略可配对，跨 seed 分割标签不可当作独立重复实验。原始 4g 表的历史测试角色重合及公开历史结果不用于本次方法选择。 [复算脚本](scripts/audit_data.py) · [输入摘要及 SHA-256](results/data/data_audit_receipt.json)
