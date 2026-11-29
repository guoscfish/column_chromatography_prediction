# 导师汇报图件清单

审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`。页码对应 01。下列文件路径为 ZIP 内路径，逐文件及逐输入的 SHA-256 与最后修改提交见 [source_manifest.json](source_manifest.json)。

| 页码 | 图件 | 名称 | 状态 | 处理 |
|---|---|---|---|---|
| P03 | `P03_al_loop_editable` | 4g 柱色谱预测的离线主动学习闭环 | verified | 新增可编辑科研图 |
| P06 | `F02_five_seed_auc_vs_endpoint` | 长期面积与终点误差给出不同排名 | verified | 直接复用 20261118 封存图 |
| P06 | `P06_combined_learning_curves` | Free LLM、CW-LCMD 与随机采样的学习曲线 | verified | P06 新版主图 |
| P07 | `P07_m117_prediction_observation` | m117：选前预测与实测的变化方向相反 | verified | 新增可编辑科研图 |
| P08 | `P08_free_decision_failure` | Free LLM 的选择、证据与执行保真 | verified | 新增可编辑科研图 |
| P10 | `P10_representation_pipeline` | 从预测输出到模型状态依赖的实验表示 | verified | 新增可编辑科研图 |
| P11 | `P11_acquisition_comparison` | 数值采集策略各自衡量什么 | verified | 新增可编辑科研图 |
| P12 | `P12_combined_numeric_panels` | 两项研究中的数值采集策略学习曲线 | exploratory | 新增可编辑科研图 |
| P13 | `P13_same_state_winner_heatmap` | 八个冻结锚点的策略赢家随状态改变 | exploratory | 新增可编辑科研图 |
| P15 | `P15_F03_hybrid16_lcmd16_two_seed` | 16+16 融合的两条历史配对轨迹 | exploratory | 直接复用 20261118 封存 F03 |
| P16 | `P16_F04_hybrid_replay_71_batches` | 同一 Hybrid 状态下，后 16 个名额的选择取舍 | exploratory | 直接复用 20261118 封存 F04 |
| P17 | `P17_qgeognn_loading_volume_sensitivity` | 冻结模型对样品体积的预测响应明显偏小 | exploratory | 直接复用 20261118 封存 F06 |
| P18 | `P18_qgeognn_condition_path` | QGeoGNN-V2 的条件补充与分位数输出 | verified | 新增可编辑科研图 |
| P19 | `P19_qgeognn_15fit_negative_control` | 两种简单 Skip 均未通过预设门槛 | verified | 直接复用 20261118 封存 F07 |
| P20 | `P20_literature_mechanism_map` | 语言模型在哪一层影响实验决策？ | verified | 新增可编辑机制图 |
| P26 | `P26_research_routes_map` | 四条研究路线及各自的可证伪问题 | proposed | 新增可编辑机制图 |
| P27 | `P27_critic_loop` | 数值 Critic 如何帮助定向修订？ | proposed | 新增可编辑机制图 |
| P28 | `P28_hypothesis_feedback_loop` | 科学假设与数值证据的双向反馈 | proposed | 新增可编辑机制图 |
| P30 | `P30_F09_selected_quantile_interval_coverage` | 已选样本的名义 80% 区间持续欠覆盖 | exploratory | 直接复用 20261118 封存 F09 |
| P31 | `P31_qualification_roadmap` | 先识别有效机制，再验证全程学习收益 | proposed | 新增可编辑机制图 |

## P03 · 4g 柱色谱预测的离线主动学习闭环

协议  历史 4g Row 开发集离线主动学习；训练集、候选集、冻结选择、揭示、固定设置重训和验证评价分步  
种子  历史主协议 157 / 887 / 2357 / 6101 / 12203；本图为机制示意  
预算  L333；每轮 +32  
指标  combined validation NRMSE；raw AULC  
分母  NRMSE 使用每种子 L333 固定目标尺度；AULC 为区间梯形面积除以 L 跨度  
支持  冻结选点后才读取已选响应；训练和评价随累计标签推进  
适用边界  现场新增实验、未揭示候选或测试标签、找到最优色谱条件

### 包内图件与 SHA-256

- `plots/P03_al_loop_editable.png` · `9438a68beaaad43c786caa899ac143add8a3f37d0406359b48ab912a85703160`
- `plots/P03_al_loop_editable.svg` · `5b72812e9933a872f758b6a3a06687c226b3f6f501983a7bcd854d889ddcd7d6`
- `plots/P03_al_loop_editable.pdf` · `9c2850afa35fc409c8f4246a3fb565a645e8aae174fa9c678522f150d7d945ae`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `studies/active_learning/comprehensive_history_diagnostics_20261112/PROTOCOL_AND_FAIRNESS_AUDIT.md` · `c80fa9d912005b398d9da93a9ad442659dd6b3266134d38d5bf9f79b5f45d332`
- `src/qgeognn_al/active_learning_v2/sequential_runner.py` · `571fa5ddd64c2777226fcf59fde707309852f9e91bcd073a28068eeb611545e7`
- `src/qgeognn_al/active_learning_v2/sequential_acquisition.py` · `412e5b69d61a915da5ea0e3d14eece735dca290bbcc8f9596905fe0969168e1b`

随包数据
- `source_audit/IMPLEMENTED_MECHANISM_READOUTS.md`

随包脚本
- `scripts/plot_mechanisms.py`

## P06 · 长期面积与终点误差给出不同排名

协议  4g Row；QGeoGNN-V2；历史观察性轨迹；seed 内配对，seed 间等权。  
种子  157, 887, 2357, 6101, 12203  
预算  L333–L1485，分母 1152 训练行；终点 L1485  
指标  raw AULC 和 combined validation NRMSE  
分母  4 策略 × 5 seed；AULC 按每个 seed 的实际预算梯形积分后除以 1152。  
支持  CW-LCMD 的长窗 AULC 更低，New CW-Free 的单一末端均值更低。  
适用边界  依据终点推定长窗标签效率，或将历史差异归因于一种 Prompt 配置。

### 包内图件与 SHA-256

- `plots/F02_five_seed_auc_vs_endpoint.png` · `af868b7e9bb2aec135a7b1e129aec9a25e88725d0d630dcc2e4ed2f15f594532`
- `plots/F02_five_seed_auc_vs_endpoint.svg` · `462aab3fd0ab0791da5d9d04241b3396d2219da8766a2a399e4302d3fdef9cc2`
- `plots/F02_five_seed_auc_vs_endpoint.pdf` · `177b04ce2b79616453a17bb5a508cbb4e07714fa64506e6002eceba9150ff8da`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `studies/reporting/advisor_ppt_20261118/sources/performance_seed_metrics.csv` · `ac6a170c258d309cc131f7d75da118c37d98a469679287c86901733f20fa04a2`
- `studies/reporting/advisor_ppt_20261118/sources/performance_summary.csv` · `a898f9235ef6aceee83984057b4bb638a0c2533d223a74f1784a58a99698655b`
- `studies/reporting/advisor_ppt_20261118/sources/PERFORMANCE_NOTES.md` · `8f7a977add7782fdddf3795da2d71fd6f7bfcfeb9c344eea2d5dc252ff4637e3`
- `studies/reporting/advisor_ppt_20261118/scripts/plot_performance.py` · `cd32043adb2178da6c60f4b73194656411eb5b134865dd211170477ada84f212`
- `studies/active_learning/llm_decision_behavior_audit_20261116/row_curves.csv` · `1f24b6a193aef5e5dfb55c7136405cffe9db39de339e0ae2976c8271b0eccbcc`

随包数据
- `source_audit/numeric_P06_long_curve_data.csv`
- `source_audit/numeric_learning_seed_metrics.csv`

随包脚本
- `scripts/audit_numeric_learning.py`
- `scripts/replot_reused_assets.py`
- `legacy/scripts/plot_performance.py`

## P06 · Free LLM、CW-LCMD 与随机采样的学习曲线

协议  4g Row 开发验证。QGeoGNN-V2，L333 冻结端点尺度，B32 历史轨迹，五 seed 等权原始检查点。  
种子  157, 887, 2357, 6101, 12203  
预算  四条历史长窗 L333–L1485。Random32 五 seed 共同比较到 L1005。  
指标  combined validation NRMSE（越低越好）。均值与 ±1 seed 样本标准差。  
分母  四方法 × 5 seed × 37 点，加 Random32 5 seed × 22 点，共 850 个逐 seed 原始档点。每个 seed 的验证集 416 行。  
支持  同一轴上观察共同窗内五策略的误差变化，以及四条长窗轨迹到 L1485 的表现。  
适用边界  五 seed Random32 长窗比较、跨预算窗 AULC 排名或纯 Prompt 消融。

### 包内图件与 SHA-256

- `plots/P06_combined_learning_curves.png` · `5980376bc6595bc8f0eac38a20ffedfb7ec61071b624e4939152511a89cba343`
- `plots/P06_combined_learning_curves.svg` · `2fc24758f3d0ffe69ef966fe5d935fe6761d008bcd612a3c599e677bbbb0d4a5`
- `plots/P06_combined_learning_curves.pdf` · `6f80142ced53a89c03e46d10c5dd43d37eeb0bf8141e5087b5f89b7c3036ea63`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `studies/reporting/advisor_ppt_20261118/sources/performance_curves.csv` · `cf94e96e378314bbc8611a02cd2b26fd7ac59516898b5c502ef6249448a07064`
- `studies/reporting/advisor_ppt_20261118/sources/PERFORMANCE_NOTES.md` · `8f7a977add7782fdddf3795da2d71fd6f7bfcfeb9c344eea2d5dc252ff4637e3`
- `studies/reporting/advisor_ppt_20261118/scripts/plot_performance.py` · `cd32043adb2178da6c60f4b73194656411eb5b134865dd211170477ada84f212`
- `studies/active_learning/llm_decision_behavior_audit_20261116/row_curves.csv` · `1f24b6a193aef5e5dfb55c7136405cffe9db39de339e0ae2976c8271b0eccbcc`
- `studies/active_learning/nocw_vs_cw_lcmd_five_to1485_20261112/reports/final_five_seed_L1485_20261116/validation_curves.csv` · `3fcbe897d7caf4351f03a4bf09c5b8bdccb35a2bd0e64cf40d128b8a66371c07`
- `reports/free_cw_final_20261112/validation_curves.csv` · `41687f4e5800d8d0a81999d6561d7ab12311213dba34b32c248550f0dc6dd9c3`
- `reports/six_methods_both_free_20261112/validation_curves.csv` · `58b9ac2afe848eb7f6dbb26a46eb93f672347972b78726d0c15dcd25dd93844e`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/tables/round_metrics.csv` · `f99bdc58f54c4beaaa58f6238e80ad41097bcbe1b152ab9f2012edd58ac37535`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/EXPERIMENT_INVENTORY.md` · `b4b363c0b31c7a93ed1f00e776a44af151b8a18244da1c721ec6ab759a8713e6`

随包数据
- `plots/P06_combined_learning_curves_plot_data.csv`

随包脚本
- `scripts/audit_numeric_learning.py`
- `scripts/plot_numeric_learning.py`

## P07 · m117：选前预测与实测的变化方向相反

协议  New CW-Free32；r10 两条同一冻结 checkpoint 预测及其已揭示实测；r11 已选两个配比只作文字旁注  
种子  887  
预算  r10 选前 L653 / r11 选前 L685；另示 r9–r11 整批验证变化  
指标  V1/V2 选前 q50 与选后实测（mL）；验证 NRMSE 下降量  
分母  r10 两个 PE/EA 条件；r11 两个延续条件；整批验证变化单独计算  
支持  选前 q50 与实测方向相反，r11 延续同一分子配比条件  
适用边界  局部独立重复、局部因果学习收益、跨 checkpoint 的连续预测曲线

### 包内图件与 SHA-256

- `plots/P07_m117_prediction_observation.png` · `c26ef89e086d100b1cf956d072eb007fdfa31e18bcc258ec2c8e0b7f03e077db`
- `plots/P07_m117_prediction_observation.svg` · `84db404bb00399806944b482932144e86245a4a90f5fb8eff199ee70f5ec3e05`
- `plots/P07_m117_prediction_observation.pdf` · `6964cfd6d794e9b2d8fd63aa32cf54835dbfd0b38dd88b39932c639d652863bc`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `studies/active_learning/comprehensive_history_diagnostics_20261112/tables/reasoning_case_evidence.csv` · `ba8b7e25019dc6e96e37ef9291776208015de7df563bf066b420af2aa7acd508`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/tables/batch_gains.csv` · `f0c7a3344c5ab5cf9439d837a40755de32e1008792b5da9faa1004f785dbea0f`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/SCIENTIFIC_REASONING_AUDIT.md` · `397c47341f727a9aaa91b71dcb70b76e1364e5cfb269aa07ed64238575b0e90d`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/figures/reasoning_states_and_discriminating_case.png` · `68e2a978e4d24390e421737d4c929c360740c92150a139d0fb99fc4c5b274e5f`
- `studies/active_learning/free_cw_sol61_xhigh_five_to1485_20261101/selections/seed_887/free_cw_sol61_xhigh_rerun32/round_10/batch_freeze.json` · `a20e1d729426d9b636de61ccd57a5b023f90bc4e6b44c79d8d9072132056e5de`
- `studies/active_learning/free_cw_sol61_xhigh_five_to1485_20261101/selections/seed_887/free_cw_sol61_xhigh_rerun32/round_10/selection.json` · `4711d32f944c70e457529369ecb942f23124a5742624cb1f69f9f4975217a3d5`
- `studies/active_learning/free_cw_sol61_xhigh_five_to1485_20261101/selections/seed_887/free_cw_sol61_xhigh_rerun32/round_10/feedback.json` · `751dc9e7efa730648dbf3fa9b06b91fdb56cf9f5781055ef0c31bbea428a81d9`
- `studies/active_learning/free_cw_sol61_xhigh_five_to1485_20261101/selections/seed_887/free_cw_sol61_xhigh_rerun32/round_11/batch_freeze.json` · `b16a5b7f844648da300a99bfb768afd9ff488e0e76858a9f111afe77f6294ff1`
- `studies/active_learning/free_cw_sol61_xhigh_five_to1485_20261101/selections/seed_887/free_cw_sol61_xhigh_rerun32/round_11/selection.json` · `af26ffbeee8cdec11800cc3b58696918b3b287bc4724c94af27e6b246a131a27`
- `studies/active_learning/free_cw_sol61_xhigh_five_to1485_20261101/selections/seed_887/free_cw_sol61_xhigh_rerun32/round_11/feedback.json` · `dbb2f9320c33852e158c2490793e3865083d890f991426bfdcfbd5dc07932fd1`

随包数据
- `source_audit/P07_m117_prediction_observation_plot_data.csv`

随包脚本
- `scripts/plot_mechanisms.py`

## P08 · Free LLM 的选择、证据与执行保真

协议  历史策略选择行为；New CW-Free 科学审计；三个 Free32 的已接受批次纠错审计  
种子  157 / 887 / 2357 / 6101 / 12203  
预算  行为 L333–1005；科学证据与纠错 L333–1485  
指标  批内严格单因素名额；身份误写下界；结构化反例；前缀与留存  
分母  每方法 3360 个名额；5760 个已选事件；871 条假设；540 个已接受批；127 前缀批初案 3634 个合法事件  
支持  批内历史观察行为差异；已确认身份误写；结构化反例与完整重答后的 ID 留存  
适用边界  服务商降级、上下文丢失、程序自动回退、提示的因果学习效应

### 包内图件与 SHA-256

- `plots/P08_free_decision_failure.png` · `7f1336175f4ac431b04f03bd2e7237b9323ffa9bd4322f05d067ae22d8bc877e`
- `plots/P08_free_decision_failure.svg` · `418dfdfadd2817e6a1458dffd29a72cb03f03fe5a32d1e5c2a82ab7d15c1121e`
- `plots/P08_free_decision_failure.pdf` · `e1d0c66c3e00ef69ba66b920f477014e570a0e56686cd7085cfe0eb5e65a74ad`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `studies/active_learning/comprehensive_history_diagnostics_20261112/tables/behavior_batches.csv` · `e1229dc4b36839f8c65aee8670aff88d987e6cbbe994ffa73641f648ebbd74e3`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/ACQUISITION_BEHAVIOR.md` · `ceca0feff147a1b2e511b660a6f21256f33a03c9ec8c337aac0c4617f1968e35`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/tables/reasoning_batches.csv` · `f76e373d29e26ef6f48a734bb63d447240ba005938f3ca308560f12ed8ddf8df`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/verification/reasoning_manual_review.json` · `5b6f54192544c1c1741770c2ea198abbc80d827c1b51a0fa353738e248a3554e`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/SCIENTIFIC_REASONING_AUDIT.md` · `397c47341f727a9aaa91b71dcb70b76e1364e5cfb269aa07ed64238575b0e90d`
- `studies/reporting/advisor_ppt_20261118/sources/f05_prefix_batches.csv` · `99e4c156c00384ec622642433640251a52a33a7c5bdea61c2d4a3a73d6204561`
- `studies/reporting/advisor_ppt_20261118/plots/F05_free_prefix_and_repair.png` · `640baa29603a1e1dbd4a3b70e49391944dfda3bcd31de19831916d0c8ac596eb`
- `studies/active_learning/volume_response_retry_audit_20261117/retry_audit_verification.json` · `06e7b256a90c815178fd784e96d06eb8876881bc70bc2eafb0e627742618395e`
- `studies/active_learning/volume_response_retry_audit_20261117/PREFIX_FAILURE_ANALYSIS.md` · `77f11b71f0188ba3abc548ab435a771b1971b40f8ccf4494d185baedf007aae1`

随包数据
- `source_audit/P08_free_decision_failure_plot_data.csv`

随包脚本
- `scripts/plot_mechanisms.py`

## P10 · 从预测输出到模型状态依赖的实验表示

协议  历史 Raw 与 CW full-network q50 柱色谱表示；每轮冻结 checkpoint；目标尺度来自 L333  
种子  历史主协议 157 / 887 / 2357 / 6101 / 12203；图为表示示意  
预算  冻结任意已审计状态  
指标  q50 两路输出敏感度；512D CountSketch  
分母  Raw s1/s2 来自每种子冻结 L333；CW 为 L333 C/W 总体标准差，ddof=0  
支持  C/W 确切变换、区间位置与跨度、预测梯度的带符号哈希  
适用边界  把输出梯度解释成候选的标签误差梯度，或把图上距离解释成真实学习收益

### 包内图件与 SHA-256

- `plots/P10_representation_pipeline.png` · `0e852bed49a0a028e299b8a07d17674d32b93c4cf5fc4e24f3bae96bdfb8e5f8`
- `plots/P10_representation_pipeline.svg` · `01c129d4580a5dbc09763572740ad5d4d38f247623ec2f7b718959ecea2e5c1f`
- `plots/P10_representation_pipeline.pdf` · `cf97955dc28026f4e902cf9dbecaa3ecc38e8c94fb39cf500bd83f5f9007d460`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `src/qgeognn_al/models/qgeognn_v2.py` · `0058ae546ed0aeb84762b1b26f343a9b622f49a2fb45aefb2434e679ba2547e2`
- `src/qgeognn_al/active_learning_v2/gradient_transforms.py` · `0ee6c707c15f3ad519056da27863ed51cfd1e0c260748770626e2536aa185e82`
- `src/qgeognn_al/active_learning_v2/gradient_features.py` · `ac0c2d36912efeb97eddeae3484fc601de1b5b3b94dd5e4570699b8d1c53b278`
- `src/qgeognn_al/active_learning_v2/sequential_runner.py` · `571fa5ddd64c2777226fcf59fde707309852f9e91bcd073a28068eeb611545e7`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/PROTOCOL_AND_FAIRNESS_AUDIT.md` · `c80fa9d912005b398d9da93a9ad442659dd6b3266134d38d5bf9f79b5f45d332`

随包数据
- `source_audit/IMPLEMENTED_MECHANISM_READOUTS.md`

随包脚本
- `scripts/plot_mechanisms.py`

## P11 · 数值采集策略各自衡量什么

协议  源码和 EPIG 原论文支持的分类概念示意；二维几何和方差符号为示意  
种子  不适用  
预算  不适用  
指标  几何覆盖、条件 log-det、积分方差、潜在函数信息、目标预测互信息  
分母  示意无实验统计分母  
支持  LCMD、MaxDet、Kernel-/GP-IVR、BALD 与 EPIG 各自的代理目标；Numerical Hybrid 的分歧筛选与 latent 覆盖  
适用边界  实验性能曲线、BALD 五种子 Row 结果、两种 IVR 的代理可互换或同排名

### 包内图件与 SHA-256

- `plots/P11_acquisition_comparison.png` · `373442bbbced61ffece4217b8631ef3924f63301b24e79d3b5718e8a0dc9d275`
- `plots/P11_acquisition_comparison.svg` · `79c6a44045148e125aff6e17676076cd2c5b2d9a85ca7ccdd107fbab9f6d0425`
- `plots/P11_acquisition_comparison.pdf` · `070656f659ab281ad31c0aba09fe7070c489689df6b9e487c49a36019910fe79`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `src/qgeognn_al/active_learning_v2/lcmd.py` · `9c0ede83a898394aa501815f7ae3641bc5f16c7c0343e75ac0a72cecf726e67d`
- `src/qgeognn_al/active_learning_v2/maxdet.py` · `ea8fde846afe418228e510c8e21e4e8f571aba21c188dec4f5d8dfe7bcfe7945`
- `src/qgeognn_al/active_learning_v2/ivr.py` · `e225af0a79a6e5bf3073e1cf57803be6c11fa9dedfe1139d382d32978ed08204`
- `src/qgeognn_al/active_learning_v2/epig.py` · `f243ba4ee3fad9c69f3bb281b82e68c1901a288d17e628873b696026c0b7e3c2`
- `src/qgeognn_al/active_learning_v2/sequential_acquisition.py` · `412e5b69d61a915da5ea0e3d14eece735dca290bbcc8f9596905fe0969168e1b`
- `studies/active_learning/epig_prediction_oriented_v2_20261117/acquisition_v2.py` · `6642f2149638f34a670efdf8ffec110df85d0d6b6bde86f3e7d553eb80ff2472`
- `studies/active_learning/epig_prediction_oriented_v2_20261117/LIMITATIONS.md` · `bbfd2286ca8a002d6a113319f5e0bf3d503f167937ba14b19360e3d196f87706`

随包数据
- `source_audit/IMPLEMENTED_MECHANISM_READOUTS.md`

随包脚本
- `scripts/plot_mechanisms.py`

## P12 · 两项研究中的数值采集策略学习曲线

协议  双面板。左为原历史 Row 采集轨迹，右为固定 F0 Matérn-3/2 GP、P1 全参考与 conditional greedy B32 的配对开发实验。共用已核对 L333 初态、固定尺度、验证选模和 scratch 配置。  
种子  157, 887, 2357, 6101, 12203  
预算  L333–L1005、22 档点，每步 32 行。GP 每臂 21 次后续拟合/seed。  
指标  4g Row combined validation NRMSE；梯形 raw AULC；L1005 NRMSE  
分母  每策略 5 seed × 22 档点；每 seed 416 验证行；AULC 预算跨度 672；GP 5 seed × 2 臂 × 21 后续拟合。  
支持  历史基线显示观察到的学习收益。GP 配对中 EPIG 五 seed 的 AULC 均较低，终点 2/5 较低。  
适用边界  跨研究统一冠军排序、GP 原概率资格通过、MaxDet 五 seed 到 L1005 或正式 BALD 学习轨迹。

### 包内图件与 SHA-256

- `plots/P12_combined_numeric_panels.png` · `b6788335ee9b05327dbab599a007821f72e03ceca2508795df4f9283a33df8bf`
- `plots/P12_combined_numeric_panels.svg` · `3c8a5dd1debe5e12788c06a90814a525c34bddf9107f12d13f3919bd6be2e1b1`
- `plots/P12_combined_numeric_panels.pdf` · `c2b87b8a8758cc5887f384f7ded1fb2f1802d1414e38232acc3c5b56ec0f80de`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `studies/active_learning/comprehensive_history_diagnostics_20261112/tables/round_metrics.csv` · `f99bdc58f54c4beaaa58f6238e80ad41097bcbe1b152ab9f2012edd58ac37535`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/tables/normalization_scales.csv` · `fd1c7b9bb0b1e40dca6f729970e19ec88c58916e9cbe6a61a269c90b12175c6d`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/tables/additional_round_metrics.csv` · `ea77211ad41c3080a3c94a6b6893a522381d91fe4361703d19c1620f600a9a10`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/PROTOCOL_AND_FAIRNESS_AUDIT.md` · `c80fa9d912005b398d9da93a9ad442659dd6b3266134d38d5bf9f79b5f45d332`
- `studies/active_learning/qgeognn_v2_row_kernel_ivr_b32/PROTOCOL.md` · `a5bb42a7ae0060d9eecb6b9dcbaa6cff977431608b17c3cec51533c2b602d49a`
- `studies/active_learning/epig_prediction_oriented_v2_20261117/validation_curves.csv` · `55ae2701386ed92216054f05d1e6b4bca921265e3789ceca9538e1c5c645234b`
- `studies/active_learning/epig_prediction_oriented_v2_20261117/seed_metrics.csv` · `8f6da727235e62c1730adc2564ae9abaa7f1825ded25e7cb030b871d25863354`
- `studies/active_learning/epig_prediction_oriented_v2_20261117/reporting_manifest.json` · `74ea2e86e10b5d467ebac1dcab49c380289b9651fd10a383183b592b4f337a76`
- `studies/active_learning/epig_prediction_oriented_v2_20261117/EXPERIMENT_PROTOCOL.md` · `ac7fe0cb3901c0c7597376cf77f93846c579887f0a0cf2b7ebce3c532702e24b`
- `studies/active_learning/epig_prediction_oriented_v2_20261117/LIMITATIONS.md` · `bbfd2286ca8a002d6a113319f5e0bf3d503f167937ba14b19360e3d196f87706`
- `studies/active_learning/epig_prediction_oriented_v2_20261117/reference/report/reference_comparisons.csv` · `2a7c37d195fea877d23761568404f2b0b57e8fb1c61c2bd5cd6d68f9c96a4a8c`

随包数据
- `plots/P12_combined_numeric_panels_plot_data.csv`
- `source_audit/numeric_learning_seed_metrics.csv`
- `source_audit/numeric_GP_paired_differences.csv`
- `source_audit/numeric_GP_initial_alignment.csv`
- `source_audit/numeric_GP_L333_reference_diagnostic.csv`
- `source_audit/numeric_additional_validation_curves.csv`
- `source_audit/numeric_learning_provenance.json`

随包脚本
- `scripts/audit_numeric_learning.py`
- `scripts/plot_numeric_learning.py`

## P13 · 八个冻结锚点的策略赢家随状态改变

协议  同一锚点冻结 L/U/checkpoint 的 24 条独立短分支，基于冻结后已公布测试聚合指标。  
种子  157, 6101  
预算  锚点 L429 或 L653，各延伸 +32 和 +64 两个已完成档点  
指标  +32 / +64 combined test NRMSE 与两批 short-AULC；越低越好  
分母  8 锚点 × 3 策略 × 2 后续拟合；每个锚点的 short-AULC 按 64 行归一化。  
支持  已冻结锚点存在赢家的状态依赖，第一批与第二批端点赢家变化 5/8，两批 short-AULC 胜数 4/4/0。  
适用边界  固定预算切换、已训练门控或一般化收益。

### 包内图件与 SHA-256

- `plots/P13_same_state_winner_heatmap.png` · `6cb4082f8a047d74efaea9938423b72576f1e73a0981ab9b8dee314f9a9acdb5`
- `plots/P13_same_state_winner_heatmap.svg` · `ba34c3902ff6f665391f2ffd14c724a46b63d372b9a1af192a51f8af32fe68e0`
- `plots/P13_same_state_winner_heatmap.pdf` · `7dbf150514b5fffad19558e0000329456a9897719c00042913220e9342945cae`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `studies/active_learning/qgeognn_v2_same_state_branching/results/branch_results.csv` · `b7f4708e51997612fde8e9e840861fdb458abee506ace5f43aae84980706d541`
- `studies/active_learning/qgeognn_v2_same_state_branching/results/winner_matrix.csv` · `8cc9b1f180aa246aba7c9470fa7db0199838749b59cbf8b084ec1c51b1824d0b`
- `studies/active_learning/qgeognn_v2_same_state_branching/results/validation_metrics.csv` · `6d07a270ddc6fe3d36a232d55f23df559d78a105f5499a0024b4edc0dd1f3f50`
- `studies/active_learning/qgeognn_v2_same_state_branching/anchor_lineage_audit.csv` · `a17f7e5845fd9c5821f35849a4175f7a0cbdf1cea91105f284a164223aecd49d`
- `studies/active_learning/qgeognn_v2_same_state_branching/postfreeze_artifact_manifest.json` · `fd5eb4a63600eda8808d9864835fbc5d4cd42684efe0d29a24e8361ac7ed0576`
- `studies/active_learning/qgeognn_v2_same_state_branching/FINAL_REPORT.md` · `34f3922577a9f402d09e6d168c2331713f94794bc93ef5db90b05202bf7bb2d3`

随包数据
- `plots/P13_same_state_winner_heatmap_plot_data.csv`
- `source_audit/numeric_learning_provenance.json`

随包脚本
- `scripts/audit_numeric_learning.py`
- `scripts/plot_numeric_learning.py`

## P15 · 16+16 融合的两条历史配对轨迹

协议  4g Row 开发验证历史配对轨迹。CW-LCMD 前16 后由 LLM 补16且一批重训。Astra/high 前缀接续 Sol/xhigh。  
种子  157 · 6101  
预算  L333–L1453；每轮 B32，L813 选前配置切换  
指标  raw AULC、combined validation NRMSE  
分母  两 seed，四条曲线各 36 点，AULC 按 1,120 个新增训练行归一；各 seed 开发验证 416 行。  
支持  融合在两个 seed 全窗 AULC 都较低，阶段存在反例。  
适用边界  五 seed 证实或科学知识、配置、选样作用的受控因果分离。

### 包内图件与 SHA-256

- `plots/F03_hybrid16_lcmd16_two_seed.png` · `5739982d06e88b35b5c4f4618192e1ebb8cf97bd3d0aed063d5277e13fc3b0e3`
- `plots/F03_hybrid16_lcmd16_two_seed.svg` · `3e1121f3d201e13983b0a6fc2d8e20b9bc0add404aa166a6ff964de250ba9d61`
- `plots/F03_hybrid16_lcmd16_two_seed.pdf` · `f523e3b7d4f7f19655e02f354636dc7c8ee85e71167cc4b5b150653c55b87e7c`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `studies/active_learning/llm_decision_behavior_audit_20261116/row_curves.csv` · `1f24b6a193aef5e5dfb55c7136405cffe9db39de339e0ae2976c8271b0eccbcc`
- `studies/active_learning/nocw_vs_cw_lcmd_five_to1485_20261112/reports/final_five_seed_L1485_20261116/validation_curves.csv` · `3fcbe897d7caf4351f03a4bf09c5b8bdccb35a2bd0e64cf40d128b8a66371c07`
- `reports/six_methods_both_free_20261112/validation_curves.csv` · `58b9ac2afe848eb7f6dbb26a46eb93f672347972b78726d0c15dcd25dd93844e`
- `studies/active_learning/decision_mechanism_followup_20261117/phase_overall.csv` · `89bef0d2b37ec33bff7cf15e9adcdb93c2f6fc04a7d92daf4c4fd2059b79a26b`
- `studies/active_learning/decision_mechanism_followup_20261117/PHASE_PERFORMANCE.md` · `79773dae136001ad1f14d1d48ae5c9120ae7311fced5e5c8662304591d5a1f83`
- `studies/reporting/advisor_ppt_20261118/sources/visual_qa.json` · `268a703157acacc48d00636ebdf45c83b862bab075877062b9593febdf18fe13`

随包数据
- `source_audit/replay_P15_plot_data.csv`
- `source_audit/replay_P15_seed_readouts.csv`

随包脚本
- `scripts/replot_reused_assets.py`
- `scripts/audit_replay_assets.py`
- `legacy/scripts/plot_performance.py`
- `legacy/scripts/plot_selection_behavior.py`
- `legacy/scripts/plot_model_figures.py`
- `legacy/scripts/audit_backup.py`

## P16 · 同一 Hybrid 状态下，后 16 个名额的选择取舍

协议  固定选前历史 H、候选 U、checkpoint、前16和128个参考 ID，比较实际 LLM 后16 与 LCMD 重放后16。  
种子  157 · 6101  
预算  157 L333–L1485，6101 L333–L1453  
指标  上样体积单因素名额比例与 CW 边际覆盖比例  
分母  每 seed 36/35 状态，各 576/560 后16名额，体积锚为 H+前16。CW 比例按状态除以仅 H 的参考距离，再在 seed 内均值。  
支持  后16的体积对照与 CW 几何覆盖有取舍，两臂都为 PE/EA 提供对照。  
适用边界  反事实标签、后16反事实训练收益或几何下降等同行级损失。

### 包内图件与 SHA-256

- `plots/F04_hybrid_replay_71_batches.png` · `2cfff35f32c8624d0de7345516daedcaff020d4c3190e839a21cda92c9162c91`
- `plots/F04_hybrid_replay_71_batches.svg` · `316a838306ac5e7c3dc994322035c019df9e7dc783868c4358d745f9b01ade0b`
- `plots/F04_hybrid_replay_71_batches.pdf` · `7facfaff1b1769d84db92ad9d5ff8ffd208f44d1d0e858cf63faaefacc83ee72`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `studies/active_learning/decision_mechanism_followup_20261117/counterfactual_batches.csv` · `dc40327ae99201e7e5248b2757a9f17fd6c84fcc1d8540c9013a4cff1cdd79c7`
- `studies/active_learning/decision_mechanism_followup_20261117/counterfactual_candidates.csv` · `bd0b5bd2a7009aba9132465dcc3699658c309dac35eaea48e08a472e8650aaf9`
- `studies/active_learning/decision_mechanism_followup_20261117/counterfactual_lcmd_trace.csv` · `436040a9358a501390c9533f71c1370e86ca498dea37aa8e0cfb95e281645ef3`
- `studies/active_learning/decision_mechanism_followup_20261117/counterfactual_selected_ids.json` · `fbae32fd3d63014838c6fdf5255640cec03fe9493918d6767e879b81c1b5130b`
- `studies/active_learning/decision_mechanism_followup_20261117/counterfactual_independent_verification.json` · `f04dc07c6d0ee3588bec4fa183408d73e899f994021d7f8f96d0ed82acf99fdb`
- `studies/active_learning/decision_mechanism_followup_20261117/counterfactual_verification.json` · `76dcdb8bb8f501bad0325707bfa71210076c0d3e2bd84a2e6ae0dc53f0d14ab8`
- `studies/active_learning/decision_mechanism_followup_20261117/HYBRID_COUNTERFACTUAL.md` · `491986e8695fcd27b0335c14072125c0fa691543f5f57fcccd3cc3b81ab0e962`
- `studies/reporting/advisor_ppt_20261118/sources/f04_f05_input_hashes.csv` · `9d6c4af2f2c56a41c224154005ab41df6da427a064444d70b121305b6aeb4b0b`
- `studies/reporting/advisor_ppt_20261118/sources/visual_qa.json` · `268a703157acacc48d00636ebdf45c83b862bab075877062b9593febdf18fe13`

随包数据
- `source_audit/replay_P16_plot_data.csv`
- `source_audit/replay_P16_seed_readouts.csv`

随包脚本
- `scripts/replot_reused_assets.py`
- `scripts/audit_replay_assets.py`
- `legacy/scripts/plot_selection_behavior.py`
- `legacy/scripts/plot_performance.py`
- `legacy/scripts/audit_selection_behavior.py`
- `legacy/scripts/plot_model_figures.py`
- `legacy/scripts/audit_backup.py`

## P17 · 冻结模型对样品体积的预测响应明显偏小

协议  F06 按预算检查相同分子单因素配对，在已观测 H 上用原冻结模型响应。独立小表为 New CW-Free 同批已选对。  
种子  157 · 887 · 2357 · 6101 · 12203  
预算  冻结 H 为 L525/L1005；另附 165 对历史已选反馈  
指标  V1/V2 实测与预测绝对差幅度（mL），五 seed 等权  
分母  L525 每端点 464 体积对/1,277 PE/EA 对，L1005 1,393/4,054。另有 165 对同批已选事件，93 分子。  
支持  原冻结 QGeoGNN 的体积响应幅度相对观测急剧变小，PE/EA 响应较明显。  
适用边界  独立泛化、反事实候选实际响应、单一模型成因或融合收益机制已证实。

### 包内图件与 SHA-256

- `plots/qgeognn_loading_volume_sensitivity.png` · `2556bbf7b80735d431f9e50f14791c35f1645b985e3c77806a8b4487a29e3624`
- `plots/qgeognn_loading_volume_sensitivity.svg` · `da631a47c7da10623bb066270f8416c9e6abf6e011aa51ea6478c736d03621c5`
- `plots/qgeognn_loading_volume_sensitivity.pdf` · `be40e91b0dc5cae56e32071cc3cf6511ce2b056f81f2d676c45197241a9bfb9c`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `studies/active_learning/volume_response_retry_audit_20261117/frozen_response_pairs.csv` · `5b340b428d26064adce5b25c1af38bd7de2fd59093e36640910fe8ad80536177`
- `studies/active_learning/volume_response_retry_audit_20261117/frozen_response_seed_budget.csv` · `b96098f3a8036e642face5aa8a77b9f2cbb6c8e85b88b77dc62abb401f18df3a`
- `studies/active_learning/volume_response_retry_audit_20261117/frozen_response_equal_seed.csv` · `f92b85eab896b564aefcb31f7c1994ef77e9796c3fb00e3f99416eed4be73658`
- `studies/active_learning/decision_mechanism_followup_20261117/condition_response_pairs.csv` · `a3b1dfefdbc253f57e764c9293e766d28dea465029ac29359147a9093488e409`
- `studies/reporting/advisor_ppt_20261118/sources/model_input_provenance.json` · `3d5e665fe74abc37c87524b9374f355ab021b424b779f91ac5a4f6cbd273e04a`
- `studies/reporting/advisor_ppt_20261118/sources/visual_qa.json` · `268a703157acacc48d00636ebdf45c83b862bab075877062b9593febdf18fe13`

随包数据
- `source_audit/replay_P17_frozen_seed_plot_data.csv`
- `source_audit/replay_P17_frozen_equal_seed_plot_data.csv`
- `source_audit/replay_P17_selected_165_seed_data.csv`
- `source_audit/replay_P17_selected_165_summary.csv`

随包脚本
- `scripts/replot_reused_assets.py`
- `scripts/audit_replay_assets.py`
- `legacy/scripts/plot_model_figures.py`
- `legacy/scripts/audit_model_figures.py`
- `legacy/scripts/plot_performance.py`
- `legacy/scripts/plot_selection_behavior.py`
- `legacy/scripts/audit_backup.py`

## P18 · QGeoGNN-V2 的条件补充与分位数输出

协议  当前主分支 QGeoGNN-V2 结构，原始成立的模型拓扑与输入字段  
种子  模型结构示意  
预算  不适用  
指标  Density × Sample Volume；加法融合；每端点三个分位数  
分母  八维条件输入；二维响应；共用线性层的六个通道  
支持  上样量经线性 8→16→128 条件支路，与图池化输出逐元素相加，接共享头和 eval clamp  
适用边界  样品体积有独立原始通路、串联融合、唯一因果瓶颈、分位数联合置信

### 包内图件与 SHA-256

- `plots/P18_qgeognn_condition_path.png` · `171b16491fb8b8331febdd916597a4db83f5ab1d3a63bbfa2e1edeb67b5d8491`
- `plots/P18_qgeognn_condition_path.svg` · `b15684e69d8c9adb682c2877d881b1632abe89a87ee3d9e10e6ad8cf3a53b60e`
- `plots/P18_qgeognn_condition_path.pdf` · `7a3efec030c42f665ce575d599b8b8aed740a7f48391511462e2d3fd0a38de4b`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `src/qgeognn_al/data.py` · `f30a1525370b7da76c6c67c1a50937522d30b4167368a279cbe012de11551978`
- `src/qgeognn_al/models/qgeognn_v2.py` · `0058ae546ed0aeb84762b1b26f343a9b622f49a2fb45aefb2434e679ba2547e2`
- `src/qgeognn_al/schemas/conditions.py` · `19475ed0f3188124232f1368f18385e920194c135898cccda2f2f25f68d809df`
- `studies/active_learning/volume_response_retry_audit_20261117/MODEL_ARCHITECTURE_AUDIT.md` · `ba355e4fa9d1f7304d5f1c8ee1461351ec356584b5b381e49d9e1177326c3f7e`

随包数据
- `source_audit/IMPLEMENTED_MECHANISM_READOUTS.md`

随包脚本
- `scripts/plot_mechanisms.py`

## P19 · 两种简单 Skip 均未通过预设门槛

协议  每 seed 同一冻结历史标签/初始化，隔离十个体积系列后从头拟合原模型、Amount Skip、Volume Skip，原 Row 开发验证选模型。  
种子  157 · 887 · 2357 · 6101 · 12203  
预算  固定原 H1005 后隔离检查组，实训 981–985 行  
指标  隔离系列 V1/V2 差分 MAE（mL）、4g Row validation combined NRMSE  
分母  15 完成拟合，每臂 68 个隔离对，开发验证 416 行/seed，五 seed 等权。  
支持  两种简单 Skip 均未达到预设局部机制和 Row 资格。  
适用边界  原 L1005 主 AL 同协议点、各 seed 均改善、所有网络改进均无效。

### 包内图件与 SHA-256

- `plots/qgeognn_15fit_negative_control.png` · `8865cb12ae3b12af3627825601f71b16ea72fa9fb43dbbe13f7145b6c25d10a5`
- `plots/qgeognn_15fit_negative_control.svg` · `e57f5f246914096e5d2f07844db4b202c95453a8d02b5a00f6a72726c025bf69`
- `plots/qgeognn_15fit_negative_control.pdf` · `3cf0bcef7a00cfcb99ae369a589ba59d9b5fd00616fa8e9fa817de438af9bde0`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `studies/active_learning/volume_response_retry_audit_20261117/ANALYSIS_PLAN.json` · `c696678df8f2915a480f4707cbe2312d734cdf10d6f29784d0448b00648008fd`
- `studies/active_learning/volume_response_retry_audit_20261117/training_independent_qa.csv` · `e78664aab747cb611c67c314b69286eb7d3b8391463ff5b76af801f2a6424008`
- `studies/active_learning/volume_response_retry_audit_20261117/control_response_pairs.csv` · `1819b8a95425b1263c2992d56afe3d926acc46983ca064760391ea557e0fe0fd`
- `studies/active_learning/volume_response_retry_audit_20261117/control_seed_summary.csv` · `19f054b106adfd5822899bef497c9ceacf4fd415a2fcc22015ffc41b149909cc`
- `studies/active_learning/volume_response_retry_audit_20261117/row_metrics.csv` · `a301065cbe3b466bedccb15b680ecd80d7da7b106cd6bdb794cabe7504988cfa`
- `studies/active_learning/volume_response_retry_audit_20261117/RESULTS_INDEPENDENT_QA.json` · `232fdf1a3893ef8b8fd62077c2cb5c37989ac803eeac21f48b79f81981456a3e`
- `studies/active_learning/volume_response_retry_audit_20261117/mechanism_gates.csv` · `62e29277fc3822c3ce7e04792c282fba84b31c9561f3cd40a6e87d59f2e02c4a`
- `studies/active_learning/volume_response_retry_audit_20261117/MODEL_COMPARISON.md` · `c91d9234b89d822429a9e961f07e3183c6d9ca33ee4e80fcc940621d9da39c43`
- `studies/reporting/advisor_ppt_20261118/sources/model_input_provenance.json` · `3d5e665fe74abc37c87524b9374f355ab021b424b779f91ac5a4f6cbd273e04a`
- `studies/reporting/advisor_ppt_assets_20261119/source_audit/replay_results.json` · `6386cd17d900c255b15f764872d4b069d51b7b4f2b33e00b938dee10ec37bd03`
- `studies/reporting/advisor_ppt_20261118/sources/visual_qa.json` · `268a703157acacc48d00636ebdf45c83b862bab075877062b9593febdf18fe13`

随包数据
- `source_audit/replay_P19_seed_plot_data.csv`
- `source_audit/replay_P19_equal_seed_plot_data.csv`
- `source_audit/replay_P19_check_denominators.csv`
- `source_audit/replay_P19_gate_plot_data.csv`

随包脚本
- `scripts/replot_reused_assets.py`
- `scripts/audit_replay_assets.py`
- `legacy/scripts/plot_model_figures.py`
- `legacy/scripts/audit_model_figures.py`
- `legacy/scripts/plot_performance.py`
- `legacy/scripts/plot_selection_behavior.py`
- `legacy/scripts/audit_backup.py`

## P20 · 语言模型在哪一层影响实验决策？

协议  论文机制与任务对照  
种子  无  
预算  无  
指标  任务与接口归类  
分母  六篇文献 / 三类机制  
支持  通过文献对读说明语言知识、采集选择、表示或模型假设可在不同层协同。  
适用边界  论文间时间继承、统一性能排名或向 Row 直接迁移。

### 包内图件与 SHA-256

- `plots/P20_literature_mechanism_map.png` · `8684435f31d087aded65e0383b56e2c1e148844659372c0f7235e62d0a25156c`
- `plots/P20_literature_mechanism_map.svg` · `b66ff9b55a9bfd757a5edcabfe920ae9e2cb3a4392b2b50c7da34dd23421c8d6`
- `plots/P20_literature_mechanism_map.pdf` · `bea4f109613a1c43eba89ecf1a8a17db5c6e989d211226633c63a66ccee3a179`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `附件/01_32页PPT完整学术内容稿.md` · `6e1b6974f1aba7b600dc9979ec848ef2ca1da90d23144daf48a500f20ba4ff36`
- `附件/03_图表论文素材与数值核对清单.md` · `541993e2458141f34fb6a9bc7b728f117e0b3a95ae7b9343477b04c5765c579e`
- [论文原始入口](https://pubs.acs.org/jcisd8/article/66/15/8833/5207735/Adaptive-human-in-the-loop-optimization-using)
- [论文原始入口](https://arxiv.org/pdf/2505.14756v1)
- [论文原始入口](https://proceedings.iclr.cc/paper_files/paper/2026/file/85381f4549b5ddf1d48e2e287d7d3d15-Paper-Conference.pdf) · `9bce8ffa9362367ff366522d10e36977722848c2f8e2059def63b0cf0b27ef5f`
- [论文原始入口](https://proceedings.iclr.cc/paper_files/paper/2026/file/f1b7a29fe9759d4c9d23f78738e40b42-Paper-Conference.pdf)
- [论文原始入口](https://doi.org/10.1038/s42256-026-01283-z)
- [论文原始入口](https://arxiv.org/pdf/2610.25747)

随包数据
- `source_audit/PROPOSAL_READOUTS.md`

随包脚本
- `scripts/plot_research_mechanisms.py`

## P26 · 四条研究路线及各自的可证伪问题

协议  拟议研究地图  
种子  无  
预算  无  
指标  依据、待检验问题、文献接口  
分母  13 条阅读笔记  
支持  四个研究问题、已有动机和 13 条笔记映射。  
适用边界  研究路线已实施、因果收益或四路线均必做。

### 包内图件与 SHA-256

- `plots/P26_research_routes_map.png` · `0f75fa72875e11cb52e99d5ba3d64ab0c940e73811106698ae583851c6471bd0`
- `plots/P26_research_routes_map.svg` · `ff5d63da14fd04494aa1f0083897a05a5c4132b0fbafb2c50354284674e3867d`
- `plots/P26_research_routes_map.pdf` · `85b199fd36e7d86b103277b2a6b5aba6ef0b8e1168ba022eda59abf59102d332`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `附件/01_32页PPT完整学术内容稿.md` · `6e1b6974f1aba7b600dc9979ec848ef2ca1da90d23144daf48a500f20ba4ff36`
- `附件/03_图表论文素材与数值核对清单.md` · `541993e2458141f34fb6a9bc7b728f117e0b3a95ae7b9343477b04c5765c579e`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/RESEARCH_DIRECTIONS.md` · `2c6a95a06f4c8ceb80518f149507d2dc7fe0701288dda7b89abffb88e1ff759a`

随包数据
- `source_audit/PROPOSAL_READOUTS.md`

随包脚本
- `scripts/plot_research_mechanisms.py`

## P27 · 数值 Critic 如何帮助定向修订？

协议  拟议同状态四臂，先记录决策再得标签  
种子  拟议五 seed  
预算  L525/L1005；B32 计划筛查  
指标  主评 Row NRMSE；辅助方案保真、覆盖与成本  
分母  5 seed × 2 状态 × 4 臂 = 40 计划 fits  
支持  可分别对比 Free 与等额外推理预算 Placebo。  
适用边界  局部修订或几何诊断已得到预测效益。

### 包内图件与 SHA-256

- `plots/P27_critic_loop.png` · `22577b67fd4740812613949bcc447b0bfd3afc0d3342362641b9830ce56f8cb4`
- `plots/P27_critic_loop.svg` · `bda286cf4452d04e2c438d24d04daf9bc5f2249294f7e8205618f40a5c271d91`
- `plots/P27_critic_loop.pdf` · `7024550bc79a55ef5d417616e3aa0ac5dfa267698857f89bfb1533c58936dc7d`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `附件/01_32页PPT完整学术内容稿.md` · `6e1b6974f1aba7b600dc9979ec848ef2ca1da90d23144daf48a500f20ba4ff36`
- `附件/03_图表论文素材与数值核对清单.md` · `541993e2458141f34fb6a9bc7b728f117e0b3a95ae7b9343477b04c5765c579e`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/RESEARCH_DIRECTIONS.md` · `2c6a95a06f4c8ceb80518f149507d2dc7fe0701288dda7b89abffb88e1ff759a`

随包数据
- `source_audit/PROPOSAL_READOUTS.md`

随包脚本
- `scripts/plot_research_mechanisms.py`

## P28 · 科学假设与数值证据的双向反馈

协议  拟议证据化假设闭环，右侧 m117 为历史已观察记录  
种子  案例 seed 887；拟议五 seed  
预算  案例 r10 选前冻结 / 选后揭示；2×2 计划 B32  
指标  案例 V1 差分（mL）；计划 Row NRMSE 及 AULC  
分母  案例两个固定条件的 PE/EA 比例；信息 2×2 计划 20 fits  
支持  可将历史观察与预测差异编码为待检验的科学主张。  
适用边界  示例竞争解释是 LLM 历史逐字答复或已解决的误差成因。

### 包内图件与 SHA-256

- `plots/P28_hypothesis_feedback_loop.png` · `73ba9db6a17ae47e193abf58ff4de92ee5f54019a24b55e9be9461e1b3a942f9`
- `plots/P28_hypothesis_feedback_loop.svg` · `40360eeeb5b49e421fae24285d4ade29971e40b6d14ec23d9cf3798fc1b45744`
- `plots/P28_hypothesis_feedback_loop.pdf` · `75c41428af93e28445eacf42ce6d6ed71e758fe7e7459cd43953c0cc6322b63c`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `附件/01_32页PPT完整学术内容稿.md` · `6e1b6974f1aba7b600dc9979ec848ef2ca1da90d23144daf48a500f20ba4ff36`
- `附件/03_图表论文素材与数值核对清单.md` · `541993e2458141f34fb6a9bc7b728f117e0b3a95ae7b9343477b04c5765c579e`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/SCIENTIFIC_REASONING_AUDIT.md` · `397c47341f727a9aaa91b71dcb70b76e1364e5cfb269aa07ed64238575b0e90d`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/tables/reasoning_case_evidence.csv` · `ba8b7e25019dc6e96e37ef9291776208015de7df563bf066b420af2aa7acd508`
- `studies/reporting/advisor_ppt_assets_20261119/source_audit/P07_m117_prediction_observation_plot_data.csv` · `3617b19e180d747ab33ae8433afeb7d69916d52e9562c3ae74144c6075039d49`

随包数据
- `source_audit/PROPOSAL_READOUTS.md`
- `source_audit/P07_m117_prediction_observation_plot_data.csv`

随包脚本
- `scripts/plot_research_mechanisms.py`

## P30 · 已选样本的名义 80% 区间持续欠覆盖

协议  已选行选前 q10–q90 与选后实测比较，每阶段以 seed 等权给均值及种子跨度。  
种子  157 · 887 · 2357 · 6101 · 12203  
预算  L333–L1485，四预算阶段  
指标  区间边际覆盖（%），不重排分位输出  
分母  180 批、5,760 个选择事件；阶段 960/1,440/960/2,400，端点各自使用同样事件数。  
支持  历史已选事件 V1 63.21%、V2 57.29%，各阶段五 seed 平均均低于名义 80%。  
适用边界  全候选池覆盖、GP 联合后验、已校准 epistemic uncertainty。

### 包内图件与 SHA-256

- `plots/F09_selected_quantile_interval_coverage.png` · `18474c52c4f1ce6ac9e467c33523539d0fc304dae943a7519ff54b9d87016464`
- `plots/F09_selected_quantile_interval_coverage.svg` · `23bb2b261efa712de20029ef7164e9ff1f1b6e975c5f3ab1e38a47e7cbe7234c`
- `plots/F09_selected_quantile_interval_coverage.pdf` · `1863519e43ab7cb9209e1846758c6e805d3a4a359c108006741037501024f494`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `studies/active_learning/comprehensive_history_diagnostics_20261112/tables/model_batch_metrics.csv` · `82fa39998836fddf89a7f80f6fb845e3e7490af97bf69b5832a66303058d797a`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/tables/model_seed_phase_errors.csv` · `565a63e1426235dc98cbbc84d39bac790f68e94c572ff14baa2df59a3790612b`
- `studies/reporting/advisor_ppt_20261118/sources/visual_qa.json` · `268a703157acacc48d00636ebdf45c83b862bab075877062b9593febdf18fe13`

随包数据
- `source_audit/replay_P30_plot_data.csv`
- `source_audit/replay_P30_overall_readouts.csv`

随包脚本
- `scripts/replot_reused_assets.py`
- `scripts/audit_replay_assets.py`
- `legacy/scripts/audit_backup.py`
- `legacy/scripts/plot_performance.py`
- `legacy/scripts/plot_selection_behavior.py`
- `legacy/scripts/plot_model_figures.py`

## P31 · 先识别有效机制，再验证全程学习收益

协议  阶段 0–3 与并行模型机制对照  
种子  拟议五 seed 起步  
预算  Critic 40 计划 fits；信息消融 20 计划 fits；长程待放行  
指标  身份/证据保真、Row NRMSE、raw AULC 与成本  
分母  40 = 5×2×4；20 = 5×2×2  
支持  资格门槛、对照与量级安排。  
适用边界  已使用的算力、已执行拟合或时间承诺。

### 包内图件与 SHA-256

- `plots/P31_qualification_roadmap.png` · `054a247c505c1595361562647d706c29e004bfac72a6068ee68a13ae0d8e0fad`
- `plots/P31_qualification_roadmap.svg` · `8722bafd8b20537f487fff48fad93a6ad58513ddaee4eb0fcb5d085807677d82`
- `plots/P31_qualification_roadmap.pdf` · `8f38df033a211dbe711ea9d4f5967721aa63cd639f27e12228400505be3e0383`

### 来源与 SHA-256（审计基准 `dff586d0d59e6821cee0a83f4fabae5a79a16d0a`）

- `附件/01_32页PPT完整学术内容稿.md` · `6e1b6974f1aba7b600dc9979ec848ef2ca1da90d23144daf48a500f20ba4ff36`
- `附件/03_图表论文素材与数值核对清单.md` · `541993e2458141f34fb6a9bc7b728f117e0b3a95ae7b9343477b04c5765c579e`
- `studies/active_learning/comprehensive_history_diagnostics_20261112/RESEARCH_DIRECTIONS.md` · `2c6a95a06f4c8ceb80518f149507d2dc7fe0701288dda7b89abffb88e1ff759a`

随包数据
- `source_audit/PROPOSAL_READOUTS.md`

随包脚本
- `scripts/plot_research_mechanisms.py`
