# 连续轨迹机制分析

在共享 L333 的五个种子中，Fixed Chemical 平均覆盖 21.4 个新分子，已封存 PureLLM 首批为 18.8。共享化学几何的平均半径降幅分别为 18.41% 与 17.55%，批次平均重合 0.8/32 行。该分析是在相同 L/U 上得到的几何比较。PureLLM 首批的效果归因和跨平台训练比较需要独立的匹配证据。[L333 同状态对照](../../../../releases/bab9c9b2c6429ca3ea7e4ede0707234b4d9eb5fc2786982079885c6d6510b725/studies/active_learning/numerical_al_v3_long_horizon_20261129/FIXED_CHEMICAL_DIAGNOSTICS.md)

访问范围为已封存的 V3 状态、只含可观测字段的选择几何和共同开发验证集。固定化学半径按各 seed 的 L333 尺度比较。生产 Fixed Chemical 选择仍以当前 L 为尺度。V2 的冻结 Random 状态提供历史参照。

[逐轮覆盖与批内冗余](mechanisms/round_coverage.csv) · [严格条件对](mechanisms/strict_batch_pairs.csv) · [局部响应](mechanisms/validation_local_response.csv) · [Hybrid K3 质量](mechanisms/ensemble_quality.csv) · [训练支持互补性](mechanisms/support_overlap.csv) · [分阶段机制图](mechanisms/selection_mechanisms.png)

## 新分子与批次结构

先在每个 seed 的已封存批内求平均，再按 seed 等权；严格条件对为相应已封存批的合计。尚未封存的历史阶段选点不外推。

| 窗口 | 方法 | seed | 批数 | 新分子 | 不同分子 | 化学半径降幅 | latent 半径降幅 | 批与 L 严格对 | 批内严格对 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L333–525 | Gradient-IVR32 | 5 | 15 | 3.00 | 30.07 | 0.052 | 0.130 | 330 | 12 |
| L333–525 | Hybrid K3 | 5 | 15 | 4.20 | 28.73 | 0.059 | 0.147 | 349 | 22 |
| L333–525 | Random32 | 5 | 15 | 3.60 | 30.07 | 0.077 | 0.045 | 402 | 11 |
| L333–525 | Fixed Chemical Coverage32 | 5 | 30 | 7.93 | 30.87 | 0.139 | 0.063 | 111 | 2 |
| L333–525 | Core-set32 | 5 | 15 | 4.00 | 28.33 | 0.057 | 0.157 | 345 | 32 |
| L333–525 | CW-LCMD32 | 5 | 15 | 3.87 | 29.07 | 0.064 | 0.122 | 286 | 15 |
| L525–813 | Gradient-IVR32 | 5 | 45 | 1.89 | 29.13 | 0.053 | 0.107 | 1490 | 39 |
| L525–813 | Hybrid K3 | 5 | 45 | 2.02 | 29.27 | 0.055 | 0.126 | 1464 | 58 |
| L525–813 | Random32 | 5 | 45 | 1.67 | 29.67 | 0.062 | 0.044 | 1558 | 39 |
| L525–813 | Fixed Chemical Coverage32 | 5 | 45 | 0.18 | 28.42 | 0.085 | 0.042 | 1267 | 100 |
| L525–813 | Core-set32 | 5 | 45 | 1.71 | 29.33 | 0.051 | 0.136 | 1550 | 57 |
| L525–813 | CW-LCMD32 | 5 | 45 | 1.64 | 29.71 | 0.058 | 0.112 | 1386 | 49 |
| L813–1005 | Gradient-IVR32 | 5 | 30 | 0.53 | 29.60 | 0.044 | 0.084 | 1491 | 26 |
| L813–1005 | Hybrid K3 | 5 | 30 | 0.43 | 29.23 | 0.055 | 0.138 | 1254 | 37 |
| L813–1005 | Random32 | 5 | 30 | 0.73 | 29.93 | 0.051 | 0.049 | 1488 | 21 |
| L813–1005 | Fixed Chemical Coverage32 | 5 | 30 | 0.03 | 29.53 | 0.068 | 0.040 | 1013 | 29 |
| L813–1005 | Core-set32 | 5 | 30 | 0.77 | 29.37 | 0.056 | 0.161 | 1299 | 38 |
| L813–1005 | CW-LCMD32 | 5 | 30 | 0.63 | 29.60 | 0.059 | 0.138 | 1238 | 30 |
| L1005–1485 | Gradient-IVR32 | 5 | 75 | 0.08 | 29.32 | 0.032 | 0.054 | 5484 | 77 |
| L1005–1485 | Hybrid K3 | 5 | 75 | 0.07 | 26.59 | 0.047 | 0.144 | 5058 | 238 |
| L1005–1485 | Random32 | 5 | 75 | 0.23 | 29.69 | 0.046 | 0.044 | 5049 | 72 |
| L1005–1485 | Fixed Chemical Coverage32 | 5 | 75 | 0.00 | 28.88 | 0.080 | 0.022 | 5715 | 103 |
| L1005–1485 | Core-set32 | 5 | 75 | 0.15 | 25.40 | 0.053 | 0.359 | 4697 | 317 |
| L1005–1485 | CW-LCMD32 | 5 | 75 | 0.05 | 28.24 | 0.056 | 0.315 | 4629 | 137 |

## 上样体积与 EA 比例的开发响应

误差是严格单因素开发对的端点差分 MAE（mL）。方向正确率只计真实变化幅度至少 0.1 mL 的对。表中比较使用同一 seed 的两次真实 checkpoint。

| 方法 | 轴 | 端点 | 预算变化 | 误差配对 seed | 起点差分 MAE | 终点差分 MAE | MAE 改善 seed | 方向配对 seed | Δ方向正确率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gradient-IVR32 | EA_fraction | V1 | L525–813 | 5 | 2.003 | 1.864 | 4 | 5 | -0.0012 |
| Gradient-IVR32 | EA_fraction | V1 | L813–1005 | 5 | 1.864 | 1.679 | 5 | 5 | +0.0442 |
| Gradient-IVR32 | EA_fraction | V1 | L1005–1485 | 5 | 1.679 | 1.591 | 3 | 5 | +0.0007 |
| Gradient-IVR32 | EA_fraction | V2 | L525–813 | 5 | 3.734 | 3.110 | 4 | 5 | +0.0211 |
| Gradient-IVR32 | EA_fraction | V2 | L813–1005 | 5 | 3.110 | 2.839 | 4 | 5 | +0.0065 |
| Gradient-IVR32 | EA_fraction | V2 | L1005–1485 | 5 | 2.839 | 2.731 | 4 | 5 | +0.0089 |
| Gradient-IVR32 | V/ul | V1 | L525–813 | 5 | 1.141 | 1.131 | 5 | 5 | -0.0080 |
| Gradient-IVR32 | V/ul | V1 | L813–1005 | 5 | 1.131 | 1.117 | 4 | 5 | +0.0000 |
| Gradient-IVR32 | V/ul | V1 | L1005–1485 | 5 | 1.117 | 1.071 | 5 | 5 | +0.0000 |
| Gradient-IVR32 | V/ul | V2 | L525–813 | 5 | 1.754 | 1.752 | 5 | 5 | +0.0557 |
| Gradient-IVR32 | V/ul | V2 | L813–1005 | 5 | 1.752 | 1.745 | 4 | 5 | -0.0046 |
| Gradient-IVR32 | V/ul | V2 | L1005–1485 | 5 | 1.745 | 1.726 | 4 | 5 | +0.0067 |
| Hybrid K3 | EA_fraction | V1 | L525–813 | 5 | 2.174 | 1.769 | 5 | 5 | -0.0033 |
| Hybrid K3 | EA_fraction | V1 | L813–1005 | 5 | 1.769 | 1.648 | 5 | 5 | +0.0549 |
| Hybrid K3 | EA_fraction | V1 | L1005–1485 | 5 | 1.648 | 1.626 | 2 | 5 | -0.0012 |
| Hybrid K3 | EA_fraction | V2 | L525–813 | 5 | 4.074 | 2.993 | 5 | 5 | +0.0172 |
| Hybrid K3 | EA_fraction | V2 | L813–1005 | 5 | 2.993 | 2.827 | 4 | 5 | +0.0165 |
| Hybrid K3 | EA_fraction | V2 | L1005–1485 | 5 | 2.827 | 2.575 | 4 | 5 | +0.0152 |
| Hybrid K3 | V/ul | V1 | L525–813 | 5 | 1.137 | 1.125 | 3 | 5 | +0.0080 |
| Hybrid K3 | V/ul | V1 | L813–1005 | 5 | 1.125 | 1.125 | 3 | 5 | -0.0080 |
| Hybrid K3 | V/ul | V1 | L1005–1485 | 5 | 1.125 | 1.114 | 4 | 5 | +0.0000 |
| Hybrid K3 | V/ul | V2 | L525–813 | 5 | 1.753 | 1.750 | 3 | 5 | +0.0422 |
| Hybrid K3 | V/ul | V2 | L813–1005 | 5 | 1.750 | 1.750 | 4 | 5 | -0.0143 |
| Hybrid K3 | V/ul | V2 | L1005–1485 | 5 | 1.750 | 1.746 | 3 | 5 | +0.0209 |
| Random32 | EA_fraction | V1 | L525–813 | 5 | 2.795 | 2.487 | 3 | 5 | +0.0139 |
| Random32 | EA_fraction | V1 | L813–1005 | 5 | 2.487 | 2.196 | 5 | 5 | +0.0163 |
| Random32 | EA_fraction | V1 | L1005–1485 | 5 | 2.196 | 2.100 | 3 | 5 | -0.0045 |
| Random32 | EA_fraction | V2 | L525–813 | 5 | 5.159 | 4.704 | 4 | 5 | -0.0014 |
| Random32 | EA_fraction | V2 | L813–1005 | 5 | 4.704 | 4.122 | 5 | 5 | +0.0004 |
| Random32 | EA_fraction | V2 | L1005–1485 | 5 | 4.122 | 3.793 | 3 | 5 | +0.0418 |
| Random32 | V/ul | V1 | L525–813 | 5 | 1.140 | 1.138 | 4 | 5 | +0.0160 |
| Random32 | V/ul | V1 | L813–1005 | 5 | 1.138 | 1.136 | 3 | 5 | +0.0000 |
| Random32 | V/ul | V1 | L1005–1485 | 5 | 1.136 | 1.126 | 4 | 5 | +0.0000 |
| Random32 | V/ul | V2 | L525–813 | 5 | 1.755 | 1.755 | 2 | 5 | -0.0537 |
| Random32 | V/ul | V2 | L813–1005 | 5 | 1.755 | 1.753 | 3 | 5 | +0.0618 |
| Random32 | V/ul | V2 | L1005–1485 | 5 | 1.753 | 1.751 | 3 | 5 | +0.0144 |
| Fixed Chemical Coverage32 | EA_fraction | V1 | L525–813 | 5 | 2.958 | 2.581 | 4 | 5 | +0.0264 |
| Fixed Chemical Coverage32 | EA_fraction | V1 | L813–1005 | 5 | 2.581 | 2.305 | 4 | 5 | -0.0167 |
| Fixed Chemical Coverage32 | EA_fraction | V1 | L1005–1485 | 5 | 2.305 | 2.008 | 5 | 5 | -0.0085 |
| Fixed Chemical Coverage32 | EA_fraction | V2 | L525–813 | 5 | 5.701 | 4.907 | 4 | 5 | -0.0237 |
| Fixed Chemical Coverage32 | EA_fraction | V2 | L813–1005 | 5 | 4.907 | 4.515 | 3 | 5 | +0.0451 |
| Fixed Chemical Coverage32 | EA_fraction | V2 | L1005–1485 | 5 | 4.515 | 3.738 | 5 | 5 | -0.0056 |
| Fixed Chemical Coverage32 | V/ul | V1 | L525–813 | 5 | 1.142 | 1.133 | 4 | 5 | +0.0143 |
| Fixed Chemical Coverage32 | V/ul | V1 | L813–1005 | 5 | 1.133 | 1.129 | 4 | 5 | +0.0080 |
| Fixed Chemical Coverage32 | V/ul | V1 | L1005–1485 | 5 | 1.129 | 1.129 | 3 | 5 | +0.0000 |
| Fixed Chemical Coverage32 | V/ul | V2 | L525–813 | 5 | 1.755 | 1.754 | 4 | 5 | +0.0349 |
| Fixed Chemical Coverage32 | V/ul | V2 | L813–1005 | 5 | 1.754 | 1.752 | 3 | 5 | +0.0067 |
| Fixed Chemical Coverage32 | V/ul | V2 | L1005–1485 | 5 | 1.752 | 1.753 | 3 | 5 | +0.0347 |
| Core-set32 | EA_fraction | V1 | L525–813 | 5 | 2.109 | 1.821 | 5 | 5 | +0.0107 |
| Core-set32 | EA_fraction | V1 | L813–1005 | 5 | 1.821 | 1.739 | 3 | 5 | +0.0566 |
| Core-set32 | EA_fraction | V1 | L1005–1485 | 5 | 1.739 | 1.599 | 5 | 5 | +0.0261 |
| Core-set32 | EA_fraction | V2 | L525–813 | 5 | 3.744 | 3.067 | 5 | 5 | +0.0581 |
| Core-set32 | EA_fraction | V2 | L813–1005 | 5 | 3.067 | 2.871 | 5 | 5 | +0.0310 |
| Core-set32 | EA_fraction | V2 | L1005–1485 | 5 | 2.871 | 2.642 | 5 | 5 | -0.0295 |
| Core-set32 | V/ul | V1 | L525–813 | 5 | 1.137 | 1.127 | 5 | 5 | +0.0240 |
| Core-set32 | V/ul | V1 | L813–1005 | 5 | 1.127 | 1.118 | 4 | 5 | +0.0000 |
| Core-set32 | V/ul | V1 | L1005–1485 | 5 | 1.118 | 1.118 | 3 | 5 | +0.0000 |
| Core-set32 | V/ul | V2 | L525–813 | 5 | 1.753 | 1.750 | 4 | 5 | +0.0608 |
| Core-set32 | V/ul | V2 | L813–1005 | 5 | 1.750 | 1.750 | 3 | 5 | -0.0202 |
| Core-set32 | V/ul | V2 | L1005–1485 | 5 | 1.750 | 1.742 | 2 | 5 | +0.0075 |
| CW-LCMD32 | EA_fraction | V1 | L525–813 | 5 | 2.253 | 1.854 | 5 | 5 | +0.0076 |
| CW-LCMD32 | EA_fraction | V1 | L813–1005 | 5 | 1.854 | 1.721 | 4 | 5 | +0.0071 |
| CW-LCMD32 | EA_fraction | V1 | L1005–1485 | 5 | 1.721 | 1.666 | 2 | 5 | +0.0631 |
| CW-LCMD32 | EA_fraction | V2 | L525–813 | 5 | 3.977 | 3.224 | 5 | 5 | +0.0129 |
| CW-LCMD32 | EA_fraction | V2 | L813–1005 | 5 | 3.224 | 3.041 | 4 | 5 | +0.0214 |
| CW-LCMD32 | EA_fraction | V2 | L1005–1485 | 5 | 3.041 | 2.693 | 5 | 5 | -0.0013 |
| CW-LCMD32 | V/ul | V1 | L525–813 | 5 | 1.139 | 1.136 | 4 | 5 | +0.0320 |
| CW-LCMD32 | V/ul | V1 | L813–1005 | 5 | 1.136 | 1.128 | 5 | 5 | +0.0000 |
| CW-LCMD32 | V/ul | V1 | L1005–1485 | 5 | 1.128 | 1.111 | 5 | 5 | +0.0000 |
| CW-LCMD32 | V/ul | V2 | L525–813 | 5 | 1.754 | 1.753 | 3 | 5 | +0.0000 |
| CW-LCMD32 | V/ul | V2 | L813–1005 | 5 | 1.753 | 1.750 | 4 | 5 | +0.0131 |
| CW-LCMD32 | V/ul | V2 | L1005–1485 | 5 | 1.750 | 1.743 | 5 | 5 | +0.0562 |

## 信号质量与互补性


| 方法 | 预算 | seed | 有效秩 | V1 方差与平方误差 ρ | V2 方差与平方误差 ρ |
| --- | --- | --- | --- | --- | --- |
| Hybrid K3 | L525 | 5 | 1.9883 | 0.3281 | 0.4227 |
| Hybrid K3 | L813 | 5 | 1.9392 | 0.3093 | 0.2193 |
| Hybrid K3 | L1005 | 5 | 1.9662 | 0.2975 | 0.3051 |
| Hybrid K3 | L1229 | 5 | 1.8440 | 0.2966 | 0.3497 |


| 预算 | 方法 | 参照 | 配对 seed | 新增训练行 Jaccard | 方法独有行 | 参照独有行 |
| --- | --- | --- | --- | --- | --- | --- |
| L525 | Gradient-IVR32 | Hybrid K3 | 5 | 0.2413 | 117.4 | 117.4 |
| L525 | Gradient-IVR32 | Random32 | 5 | 0.0312 | 180.4 | 180.4 |
| L525 | Gradient-IVR32 | Fixed Chemical Coverage32 | 5 | 0.0545 | 172.2 | 172.2 |
| L525 | Gradient-IVR32 | Core-set32 | 5 | 0.2486 | 115.6 | 115.6 |
| L525 | Gradient-IVR32 | CW-LCMD32 | 5 | 0.2058 | 126.6 | 126.6 |
| L525 | Hybrid K3 | Random32 | 5 | 0.0352 | 179.0 | 179.0 |
| L525 | Hybrid K3 | Fixed Chemical Coverage32 | 5 | 0.0562 | 171.6 | 171.6 |
| L525 | Hybrid K3 | Core-set32 | 5 | 0.4163 | 79.2 | 79.2 |
| L525 | Hybrid K3 | CW-LCMD32 | 5 | 0.2308 | 120.0 | 120.0 |
| L525 | Random32 | Fixed Chemical Coverage32 | 5 | 0.0323 | 180.0 | 180.0 |
| L525 | Random32 | Core-set32 | 5 | 0.0329 | 179.8 | 179.8 |
| L525 | Random32 | CW-LCMD32 | 5 | 0.0369 | 178.4 | 178.4 |
| L525 | Fixed Chemical Coverage32 | Core-set32 | 5 | 0.0533 | 172.6 | 172.6 |
| L525 | Fixed Chemical Coverage32 | CW-LCMD32 | 5 | 0.0516 | 173.2 | 173.2 |
| L525 | Core-set32 | CW-LCMD32 | 5 | 0.2130 | 124.6 | 124.6 |
| L813 | Gradient-IVR32 | Hybrid K3 | 5 | 0.3080 | 254.2 | 254.2 |
| L813 | Gradient-IVR32 | Random32 | 5 | 0.0895 | 401.2 | 401.2 |
| L813 | Gradient-IVR32 | Fixed Chemical Coverage32 | 5 | 0.1235 | 374.6 | 374.6 |
| L813 | Gradient-IVR32 | Core-set32 | 5 | 0.3047 | 255.8 | 255.8 |
| L813 | Gradient-IVR32 | CW-LCMD32 | 5 | 0.2673 | 277.6 | 277.6 |
| L813 | Hybrid K3 | Random32 | 5 | 0.0856 | 404.4 | 404.4 |
| L813 | Hybrid K3 | Fixed Chemical Coverage32 | 5 | 0.1260 | 372.6 | 372.6 |
| L813 | Hybrid K3 | Core-set32 | 5 | 0.4215 | 195.6 | 195.6 |
| L813 | Hybrid K3 | CW-LCMD32 | 5 | 0.2851 | 267.2 | 267.2 |
| L813 | Random32 | Fixed Chemical Coverage32 | 5 | 0.0897 | 401.0 | 401.0 |
| L813 | Random32 | Core-set32 | 5 | 0.0875 | 402.8 | 402.8 |
| L813 | Random32 | CW-LCMD32 | 5 | 0.0886 | 402.0 | 402.0 |
| L813 | Fixed Chemical Coverage32 | Core-set32 | 5 | 0.1201 | 377.2 | 377.2 |
| L813 | Fixed Chemical Coverage32 | CW-LCMD32 | 5 | 0.1102 | 384.8 | 384.8 |
| L813 | Core-set32 | CW-LCMD32 | 5 | 0.2656 | 278.6 | 278.6 |
| L1005 | Gradient-IVR32 | Hybrid K3 | 5 | 0.3138 | 351.2 | 351.2 |
| L1005 | Gradient-IVR32 | Random32 | 5 | 0.1287 | 518.8 | 518.8 |
| L1005 | Gradient-IVR32 | Fixed Chemical Coverage32 | 5 | 0.1601 | 486.6 | 486.6 |
| L1005 | Gradient-IVR32 | Core-set32 | 5 | 0.3195 | 346.6 | 346.6 |
| L1005 | Gradient-IVR32 | CW-LCMD32 | 5 | 0.2852 | 373.8 | 373.8 |
| L1005 | Hybrid K3 | Random32 | 5 | 0.1241 | 523.8 | 523.8 |
| L1005 | Hybrid K3 | Fixed Chemical Coverage32 | 5 | 0.1615 | 485.2 | 485.2 |
| L1005 | Hybrid K3 | Core-set32 | 5 | 0.4247 | 271.6 | 271.6 |
| L1005 | Hybrid K3 | CW-LCMD32 | 5 | 0.3105 | 353.6 | 353.6 |
| L1005 | Random32 | Fixed Chemical Coverage32 | 5 | 0.1249 | 522.8 | 522.8 |
| L1005 | Random32 | Core-set32 | 5 | 0.1284 | 519.2 | 519.2 |
| L1005 | Random32 | CW-LCMD32 | 5 | 0.1263 | 521.4 | 521.4 |
| L1005 | Fixed Chemical Coverage32 | Core-set32 | 5 | 0.1676 | 479.4 | 479.4 |
| L1005 | Fixed Chemical Coverage32 | CW-LCMD32 | 5 | 0.1521 | 494.6 | 494.6 |
| L1005 | Core-set32 | CW-LCMD32 | 5 | 0.3084 | 355.4 | 355.4 |
| L1229 | Gradient-IVR32 | Hybrid K3 | 5 | 0.3258 | 455.8 | 455.8 |
| L1229 | Gradient-IVR32 | Random32 | 5 | 0.1802 | 622.4 | 622.4 |
| L1229 | Gradient-IVR32 | Fixed Chemical Coverage32 | 5 | 0.1890 | 611.2 | 611.2 |
| L1229 | Gradient-IVR32 | Core-set32 | 5 | 0.3262 | 455.4 | 455.4 |
| L1229 | Gradient-IVR32 | CW-LCMD32 | 5 | 0.3090 | 473.0 | 473.0 |
| L1229 | Hybrid K3 | Random32 | 5 | 0.1761 | 627.8 | 627.8 |
| L1229 | Hybrid K3 | Fixed Chemical Coverage32 | 5 | 0.1948 | 604.0 | 604.0 |
| L1229 | Hybrid K3 | Core-set32 | 5 | 0.4327 | 355.0 | 355.0 |
| L1229 | Hybrid K3 | CW-LCMD32 | 5 | 0.3563 | 425.4 | 425.4 |
| L1229 | Random32 | Fixed Chemical Coverage32 | 5 | 0.1776 | 625.8 | 625.8 |
| L1229 | Random32 | Core-set32 | 5 | 0.1784 | 624.8 | 624.8 |
| L1229 | Random32 | CW-LCMD32 | 5 | 0.1780 | 625.4 | 625.4 |
| L1229 | Fixed Chemical Coverage32 | Core-set32 | 5 | 0.2051 | 591.2 | 591.2 |
| L1229 | Fixed Chemical Coverage32 | CW-LCMD32 | 5 | 0.1999 | 597.6 | 597.6 |
| L1229 | Core-set32 | CW-LCMD32 | 5 | 0.3565 | 425.2 | 425.2 |
| L1485 | Gradient-IVR32 | Hybrid K3 | 5 | 0.3746 | 524.2 | 524.2 |
| L1485 | Gradient-IVR32 | Random32 | 5 | 0.2389 | 707.8 | 707.8 |
| L1485 | Gradient-IVR32 | Fixed Chemical Coverage32 | 5 | 0.2476 | 694.8 | 694.8 |
| L1485 | Gradient-IVR32 | Core-set32 | 5 | 0.3426 | 564.2 | 564.2 |
| L1485 | Gradient-IVR32 | CW-LCMD32 | 5 | 0.3319 | 578.0 | 578.0 |
| L1485 | Hybrid K3 | Random32 | 5 | 0.2445 | 699.4 | 699.4 |
| L1485 | Hybrid K3 | Fixed Chemical Coverage32 | 5 | 0.2600 | 676.6 | 676.6 |
| L1485 | Hybrid K3 | Core-set32 | 5 | 0.4838 | 401.0 | 401.0 |
| L1485 | Hybrid K3 | CW-LCMD32 | 5 | 0.4151 | 476.8 | 476.8 |
| L1485 | Random32 | Fixed Chemical Coverage32 | 5 | 0.2405 | 705.4 | 705.4 |
| L1485 | Random32 | Core-set32 | 5 | 0.2387 | 708.0 | 708.0 |
| L1485 | Random32 | CW-LCMD32 | 5 | 0.2390 | 707.8 | 707.8 |
| L1485 | Fixed Chemical Coverage32 | Core-set32 | 5 | 0.2708 | 661.2 | 661.2 |
| L1485 | Fixed Chemical Coverage32 | CW-LCMD32 | 5 | 0.2916 | 632.0 | 632.0 |
| L1485 | Core-set32 | CW-LCMD32 | 5 | 0.4319 | 457.2 | 457.2 |

这些差异描述两条路径的训练支持。互补性对联合训练的收益仍需另行验证。

[早期几何与后期收益、批次信号与下一轮真实收益的相关](mechanism_associations.csv)包含可计算的 Spearman ρ。跨 seed 早期与晚期关联以实际取得的已封存早期批为输入。每个方法最多五个 seed。重复预算点关联是轨迹内观察，持续训练中的策略效能与因果机制应分别解读。

Gradient-IVR 的单位噪声风险是数学代理指标。概率资格沿用 V2 审计的失败结论，跨数据集可靠性需要独立确认。

L1485 使用末轮主模型预测。Hybrid K3 的回执来自具有实际采集的源轮。
