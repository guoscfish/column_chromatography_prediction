# 同一次拟合的 Trajectory-IVR 诊断

Seed 157 公共 L333/U2997 的 EIT 重放保存了第 10、30、80 轮和最佳第 93 轮权重。CPU 从这四个实际权重提取全池双端点 q50 梯度，使用原 L333 端点尺度、同一行顺序和冻结映射种子。最佳权重的 128 和 512 维梯度共用反向计算。此次 CPU 诊断未读取任何真实标签、未揭示新候选或拟合新模型。EIT 的观察器重放在该设备上完全一致，但本次重放权重散列不同于历史 A0，历史拟合复用门槛仍未通过，且 CPU 加速路径未通过 GPU 逐行梯度资格。[实际捕获与 CPU 工件回执](results/trajectory_cpu_seed157_L333/extraction_receipt.json) · [重放资格](results/phase1_fast_DaCCU6/seed_157/L333/parity.json) · [CPU 与 GPU 梯度检查](results/phase1_fast_DaCCU6/seed_157/L333/fast_bank_failure.json)

## 训练阶段改变核尺度、方向与选点

| checkpoint | 等迹缩放前的核平均对角元 | 核有效秩 | 到最佳的 CKA | 与最佳 128 的 singleton Spearman | 与最佳 128 的 B32 重合 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 | 657.87 | 8.61 | 0.272 | 0.394 | 0 |
| 30 | 6191.07 | 17.35 | 0.700 | 0.797 | 6 |
| 80 | 11786.40 | 23.43 | 0.981 | 0.972 | 17 |
| 93（最佳） | 12661.04 | 23.39 | 1.000 | 1.000 | 32 |

第 10 轮核平均对角元仅为最佳的 5.2%，说明直接拼接时训练末期会获得更大的核权重。等迹缩放后仍有阶段几何差异。即使第 80 轮的 CKA 为 0.981，B32 仍更换了 15 行。早期变化也出现在条件响应方向。6,829 个严格 EA 差值对上，第 10、30、80 轮的 q50 梯度差向量对最佳的中位余弦分别为 V1 **0.014、0.447、0.945** 和 V2 **0.047、0.520、0.948**。同样计算的 2,315 个上样体积配对中，第 10 轮已达 V1 **0.835** 和 V2 **0.865**，且这些差值向量的范数比 EA 对比低多个数量级。这里比较的是梯度差值，模型是否更准确地学习条件响应仍依赖真实测量值及同合同重训。[阶段数据](results/trajectory_cpu_seed157_L333/kernel_stages.csv) · [完整 CKA 矩阵](results/trajectory_cpu_seed157_L333/kernel_cka_matrix.csv) · [逐条件对结果](results/trajectory_cpu_seed157_L333/condition_pairs.csv.gz)

## 历史与同模型对照改变归因

| 选点来源 | 与历史 A0 重合 | 与重放最佳 512 重合 | 与重放最佳 128 重合 | 以重放最佳 512 为目标时达到其贪心方差减量 |
| --- | ---: | ---: | ---: | ---: |
| 历史已发布 A0 | 32 | 8 | 8 | 96.74% |
| 重放最佳 512 | 8 | 32 | 7 | 100.00% |
| 重放最佳 128 | 8 | 7 | 32 | 98.54% |
| A1 轨迹核联合条件化 | 8 | 6 | 10 | 95.52% |
| A2 分状态条件化后融合 | 11 | 9 | 18 | 98.58% |

A1 与 A2 的全池 B32 只重合 9 行，singleton 排名 Spearman 为 0.779。两者相对同一重放权重的 128 维对照也有差异。历史 A0 与重放最佳 512 同属 Current-U 方法但重合 8 行，单 checkpoint 重放更换的行数已足以解释大量历史 A0 差异。共同目标只测量这些批次在同一冻结 512 维后验下的方差下降。当前结果确认阶段改变核和排序，无法确认多 checkpoint 能改善实际训练收益。历史 A0 比较取发布回执中的 B32 顺序，因此未构造历史全池 singleton 排名。[选点与 canonical ID](results/trajectory_cpu_seed157_L333/selected_B32.csv) · [共同目标](results/trajectory_cpu_seed157_L333/methods_common_objective.csv) · [singleton 排名](results/trajectory_cpu_seed157_L333/singleton_spearman.csv) · [结果图](results/trajectory_cpu_seed157_L333/trajectory_sensitivity.png)

四个 CPU 提取耗时 27.99、27.43、27.95、29.12 秒，含输入核对与写盘总耗时 114.07 秒。后续分析 14.43 CPU 秒，包括四个阶段与五个对照的方差计算、逐条件差值与绘图。A1、A2 的单次选择计算分别为 1.22 和 0.56 秒，对照最佳 512 为 1.15 秒。保存了 5 个未缩放 bank、全量有序 L/U、全池单点评分、逐步选点回执和散列。[提取入口](extract_trajectory_sensitivity.py) · [分析入口](analyze_trajectory_sensitivity.py) · [分析工件校验](results/trajectory_cpu_seed157_L333/analysis_receipt.json)

## 保持 GPU 逐行算法的提取优化路径

评估模式下，记 q50 对应输出行权重为 \(w_e\)，骨干池化表示为 \(g\)，条件残差为 \(c\)，预激活为 \(z_e=w_e^\top(g+c)+b_e\)。原模型先应用 ReLU 再 clamp 到 \([0,10^8]\)。用同一个实际 \(z_e\) 计算门控后，骨干和条件参数的 VJP 分别为 \(Dg^\top w_e\) 和 \(Dc^\top w_e\) 乘以该门控。预测层梯度只占目标输出行，权重部分来自 \(g+c\)，偏置部分为 1，再乘同一门控。实现时应沿用 PyTorch 边界导数及原模型形状，尤其核验 \(z_e=0\)、\(z_e=10^8\) 和邻域。[原模型](../../src/qgeognn_al/models/qgeognn_v2.py) · [条件分支](../../src/qgeognn_al/schemas/conditions.py)

在同一 checkpoint 内，先按骨干实际读取的图张量和边特征的字节分组，分别缓存两端点未门控的骨干 VJP 投影。骨干读取含 PE/EA 衍生量的边输入，单独使用分子标识会合并有差别的骨干输入。条件分支按实际池化后的四个连续量和溶剂 embedding **索引** 分组，索引的区分决定 embedding 梯度写入的参数行。用共享的全局参数 CountSketch 拼合骨干、条件和解析稀疏预测层贡献，保留每个候选 canonical 行并维持原始顺序。同一组可复用梯度计算，候选身份和后验中的实验计数仍逐行保留。在每个保存点重新计算门控、特征和 VJP。[图张量构造](../../src/qgeognn_al/data.py) · [已验证的完全相同输入组](results/cpu_stage_cal_n0tLXb/result/model_input_aliases.json)

这一路径仅作代数分解提案。浮点归约顺序、稀疏累加顺序和接近零门控会改变输出梯度或近并列排序。实际资格应先记录独特骨干和条件指纹的数量，再比较同一 GPU 逐行参考、元素误差和相对 Frobenius，并在排除与标签相关的差异后比较完整有序 B32。若优化只减少少数重复梯度或无法通过排序资格，原 GPU 逐行路径仍为正式入口。[历史 CPU 逐行比较](results/cpu_row_cal_qlS5Y8/result/equivalence.json) · [本轮 GPU 缓存入口](gpu_screen.py)
