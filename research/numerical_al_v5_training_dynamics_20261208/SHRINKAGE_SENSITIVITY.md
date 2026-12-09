# 更新幅度校准对批次类型的敏感性

从 seed 157 的校准集逐一去掉 Current-U IVR、Core-set、Fixed Facility Location 或 PureLLM replay 批次，每次使用其余三种 B32 的归档线性更新与冷启动更新，重新估计原定义的 V1/V2 两个缩放系数。随后对同一组独立种子 887、2357、6101、12203 的完整四候选菜单评分，并单独统计与被省略批次同类型的四个案例。原四批校准的系数和全部 16 个评估更新误差通过复算校验。拟合系数只使用归档预测差，菜单风险评分使用原 416 行的历史开发真值。全部计算离线完成，新增 CPU/GPU 拟合、当前 U 真值读取与封存测试访问均为 0。[归档及来源校验](results/shrinkage_type_sensitivity/receipt.json) · [原校准回执](results/linear_update_shrinkage/receipt.json)

| seed 157 校准集省略类型 | V1/V2 系数 | 优于零更新（16 批） | 优于静态更新（16 批） | 同被省略类型优于零更新（4 批） | 同 seed 菜单 Spearman 为正（4 菜单） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 保留四批 | 0.226 / 0.265 | 14 | 16 | — | 4 |
| Current-U IVR | 0.206 / 0.232 | 16 | 16 | 4 | 4 |
| Core-set | 0.237 / 0.273 | 14 | 16 | 4 | 3 |
| Fixed Facility Location | 0.221 / 0.254 | 16 | 16 | 4 | 4 |
| PureLLM replay | 0.254 / 0.325 | 13 | 16 | 2 | 3 |

四种省略下，校准更新误差的中位数为 0.3515–0.3558，均低于未缩放线性的 0.5494。去掉 PureLLM replay 引起最大的系数变化，V2 由 0.265 升至 0.325，此时独立 seed 中同类型批次只有 2/4 优于零更新。Seed 2357 的菜单 Spearman 在去掉 Core-set 或 PureLLM replay 时由 +0.4 变为 −0.2。各设定在四个菜单中选中的首名批次完全相同，均命中 2/4 个真实最优批次，中位 regret 均为 0.0069 NRMSE。[按案例配对](results/shrinkage_type_sensitivity/paired_cases.csv) · [各 seed 排序与 regret](results/shrinkage_type_sensitivity/paired_ranks.csv) · [汇总](results/shrinkage_type_sensitivity/sensitivity.csv)

每次去掉一种校准批次，缩放仍在所有 16 个独立种子案例中优于未缩放更新。具体系数和菜单完整排序仍随历史批次构成变化。各省略设定使用同一组历史菜单和同一个校准 seed，不能合并为更多独立样本。本补充检验未重估定量推进门槛，也未建立对未知候选的在线校准资格。[复现代码](shrinkage_batch_type_sensitivity.py)
