# 4g 柱色谱主动学习研究

三轮研究沿用五个正式行划分。Scientific P0 与后续 Sol/max 提议分别计量。指标来自参与早停的开发集。共同起点的单步比较不能拼成连续学习曲线。

| 研究问题 | 结果 | 复核 |
|---|---|---|
| 在哪个预算切换，局部 IVR 修订是否值得 | [原主研究](scientific_ivr_complementarity_20261212/REPORT.md) · [历史实验清单](scientific_ivr_complementarity_20261212/ARCHIVE.md) | [合同](scientific_ivr_complementarity_20261212/CONTRACT.md) · [复核入口](scientific_ivr_complementarity_20261212/RUNBOOK.md) |
| 首轮后切换、Sol/max 从 L333 复现、固定批次重复训练 | [追加研究](scientific_ivr_overnight_20261213/REPORT.md) | [计划](scientific_ivr_overnight_20261213/PROTOCOL.md) · [复核入口](scientific_ivr_overnight_20261213/RUNBOOK.md) |
| 第三批的分歧、分子覆盖、整批筛选和自适应空间 | [最新报告](scientific_ivr_generalization_20261213/REPORT.md) · [增量成本](scientific_ivr_generalization_20261213/cost.csv) | [离线验收](scientific_ivr_generalization_20261213/test.sh) · [复核入口](scientific_ivr_generalization_20261213/RUNBOOK.md) |

## Git 归档

原研究分支截至 `530ca6e5d` 的提交已纳入 `main` 历史。[数值实验 V5](numerical_al_v5_training_dynamics_20261208/README.md)沿用已核验的 Git 归档。可再生成的权重、梯度、临时启动记录与逐对中间表保留在本地。汇总、训练回执、时序和失败证据按各研究合同收录。

上表三个目录的 `SHA256SUMS` 校验各自发布版。发布时移除了失效进程号、空日志和单独的连接关闭提示，隐去了个人目录与 SSH 登录信息。未改变统计表、图、训练结果、采集和训练合同。原始校验清单本身的 SHA-256 依次为

```text
7e8d10cdc30fd4aec7fac3c01ae677958c81e01671e404f6a387d5a0246e5388  scientific_ivr_complementarity_20261212
b8bf2cf65f11c47b133b89c18ed536deaf636fff382671a76a93787be0b81093  scientific_ivr_overnight_20261213
78b6a46969940b5142c55328294cde70540f1d4ba938f23f60f759eebf6a62c5  scientific_ivr_generalization_20261213
```

离线复核无需 SSH 或 API 凭据。需要回收服务器工件时，先在本机 SSH 配置中设置实际地址、端口、身份文件和已验证的主机指纹，再把 `EIAS_HOST` 和 `IDT_HOST` 指向相应别名。需要 `REMOTE_HOST` 的旧入口沿用各自说明。生成和训练入口会产生实际开销。
