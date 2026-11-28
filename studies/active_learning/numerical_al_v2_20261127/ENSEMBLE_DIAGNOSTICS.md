# L333 经验协方差与冻结编码器诊断

五个 seed 的共享 Random/Hybrid L333 锚点均完成。成员 0 使用同状态 CUDA 主模型，成员 1/2 使用历史 CUDA Hybrid 的原始 checkpoint。三成员对当前 U 和验证集重新在 CPU 推理。原归档中成员 1/2 的候选 q50 与 CPU 重放对齐到同一 ID 后，原量纲最大绝对差为 0.000114。五个 seed 的 CPU QBC Top25% 与归档 CUDA 短名单各有 750/750 重合。成员训练与预测哈希、种子、epoch、耗时见 [成员收据](ensemble_diagnostics/members.csv)。

## 同一后验上的目标对照

以下百分比为标准化端点等权的**经验协方差代理风险下降**，按每条完整 B32 逐行条件化重放。QBC、IVR 和 EPIG 使用同一 K=3 因子。IVR 参考总体为 2,997 个当前 U 行。Gaussian EPIG 使用预固定 U 采样规则得到每 seed 256 个参考行，以 singleton 分数排序。历史 Hybrid 批用同状态收据绑定后重放。

| 方法 | 五 seed 均值 | 范围 |
| --- | ---: | ---: |
| Gaussian EPIG 单点 Top32 | 96.13% | 94.43%–97.28% |
| QBC32 | 96.28% | 94.72%–97.42% |
| Ensemble-IVR32 | 96.66% | 95.90%–97.46% |
| 原 CUDA Hybrid32 | 90.06% | 87.60%–93.88% |

对每个 seed，允许全池选择与限制在原 CUDA Top25% 短名单的 Ensemble-IVR 得到完全一致的 B32。该短名单在此代理上没有遗漏更优贪心行。几何覆盖和真实重训影响由其他实验检验。QBC 和 IVR 单点排序 Spearman 为 0.976–1.000，QBC 与 Gaussian EPIG 为 0.993–1.000。条件化 IVR 的批次与 QBC 有 17–30 项重合。假定噪声方差乘以 0.25 或 4 时，Ensemble-IVR 与默认批重合 30–32 项，剩余风险的绝对尺度明显变化。逐候选分数、每个成员的标准化 q50、短名单项、EPIG 参考项及各方法排名见 [逐行结果](ensemble_diagnostics/pool_scores.csv)。

所有 K=3 经验协方差的数值秩为 2，有效秩 1.77–2.00。每 seed 固定抽取 4,096 个不同输入行对，四类端点组合的平均绝对相关为 0.636–0.645。少数潜方向可造成很强的跨行相关。冻结编码器 BLR 具有 258 个正特征值，有效秩 67.3–109.2，正谱的条件数约 17 万–925 万。BLR 默认噪声独立、各端点头先验独立，跨端点协方差因此为零。先验精度从 0.25 到 4 时，BLR 初始潜变量风险约降低至原来的 28%–31%。[特征谱](ensemble_diagnostics/spectrum.csv) · [噪声与先验敏感性](ensemble_diagnostics/sensitivity.csv)

![B32 代理风险下降与重复使用的验证集覆盖率](ensemble_diagnostics/proxy_risk_and_coverage.png)

## 开发集上的概率检查

验证目标曾用于选择全部 QGeoGNN checkpoint。五折按 canonical SMILES 分组，只用于交叉拟合方差对照和评估跨行条件预测。编码器和主模型沿用完整训练与原验证选择。诊断保留 K=3 成员均值与主模型均值两种配法，以便区分均值变化和协方差作用。

- unit-noise 中心 80% 区间的五 seed 平均覆盖率，K=3 成员均值为 V1 94.4%、V2 95.2%，latent BLR 为 V1 94.1%、V2 95.1%。本次单位噪声在已观察到的开发数据上明显偏宽。
- 成员均值的绝对误差与预测绝对大小的平均 Spearman 为 0.560/0.520，与经验方差为 0.385/0.471。预测大小方差控制的五 seed 平均边际 NLL 为 0.896/0.688，加入经验方差后为 1.015/0.810。BLR 加入方差信号的边际 NLL 平均变化约 +0.001/−0.001，seed 分歧明显。
- 用其他四折的可见验证残差条件化后，成员均值配经验协方差的联合 NLL 均值从 2.322 升至 2.380。主模型均值配相同经验协方差从 2.350 升至 2.380。BLR 从 2.423 降至 2.390。另给出只从四折估计常量偏差的标准化 RMSE 参照。
- K=3 成员均值的标准化 V1/V2 残差均值协方差为 0.419，模型潜变量估计为 0.030。差异可以包含模型偏差和未学习结构，现有设计无法归因到测量噪声。

所有后验保留为探索性代理。真实 K=5/K=10、额外阶段的实测多成员后验、训练全链路交叉拟合、独立开发确认，以及物理测量噪声识别均为 **NOT RUN**。历史锚点只包含三位成员，锚点以外 Random 快照只有主模型。没有用额外拟合构造新成员或新编码器。盲目提高协方差秩对校准的效果暂无证据，结构化核收缩未纳入本次实测。 [边际检查](ensemble_diagnostics/development_endpoints.csv) · [联合检查](ensemble_diagnostics/development_joint.csv)

## 复现与计算

运行 `capture_frozen --round 0` 生成五个带哈希的 CPU 推理记录，再用同一仓库环境执行

```bash
python -m studies.active_learning.numerical_al_v2_20261127.ensemble_diagnostics \
  --capture-root /path/to/capture \
  --output /path/to/diagnostics
```

研究未新增 QGeoGNN fit 或 CUDA 使用量。历史 CUDA 主成员的五 seed 训练合计 153.22 秒，两个辅助成员分别合计 168.29 和 156.26 秒，这些 GPU 成本属于历史基线。BLR 只进行了 CPU 共轭求解。结果和输入绑定见 [运行收据](ensemble_diagnostics/receipt.json)。

以上为原历史 K3 档案。独立同卡 A100 的[真实 K3/K5/K10 与晚期 K3 结果](NESTED_A100_DIAGNOSTICS.md)已独立封存。
