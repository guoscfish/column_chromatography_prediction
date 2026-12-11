# GPFS 起点与历史短窗核验

2026 年 12 月 11 日在 EIT 42111 上只读核验。Task D 的 10/10 个 L429 原始起点和 A1 的 5/5 条 L429→493 Scientific 前缀通过归档核验。A 与 B 两臂全部 40 个 L333–429 训练节点的 checkpoint 和拟合回执散列与发布表一致。A1 的 15 个归档 checkpoint 和开发 NRMSE 与发布表一致。发布表的 A1 拟合回执散列字段为空，A1 回执及其文件实际散列由 GPFS 检查。 [逐 seed 核验回执](gpfs_admission_20261211.json)

核验按各 seed 原始 split 检查有序 L/U、416 行开发支持和固定训练初始化，复核每轮完整 B32、当时预测、选择与揭示回执的摘要绑定。Scientific 路径另核验原系统提示、出站请求、接受的 provider 响应、实际选择、M2 和从原 Task D 恢复的工件。数值路径复核 Current-U 梯度 bank 的 checkpoint、L/U 顺序、参考分布和 CountSketch 维度。读数限于已经封存的日志、凭证和允许的模型工件。新增拟合、API 请求和标签表访问均为 0。

五条 Task D 数值臂的 L429 checkpoint、原顺序 L/U 数组和开发支持与已发布 V3 `gradient_ivr32` 的实际文件完全一致。V3 后续 L461 和 L493 也是已发布的训练结果，同窗口 15 个 V3 拟合回执散列与发布表相符。S-origin 已有 A1 的 S 结果，N-origin 已有 V3 的 N 结果。两组都属于已见单臂结果的探索性状态。这次归档核验仅判定起点一致性和历史输入完整性，后续运行所需的物理 GPU、训练与出站路由资格另由执行台账核验。 [V3 发布索引](../../studies/active_learning/numerical_al_v3_long_horizon_20261129/reports/sealed_L1485/per_round.csv)

将本研究脚本通过已固定主机密钥的 EIT SSH 会话送入服务器 Python 的标准输入。以工作区根为本地当前目录。

```bash
ssh -i "$EIT_IDENTITY_FILE" -p "$EIT_PORT" \
  -o "HostKeyAlias=$EIT_KNOWN_HOST_ALIAS" -o IdentitiesOnly=yes \
  -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no \
  "$EIT_LOGIN" \
  'cd /1/column_chromatography_prediction && environment/venv/bin/python -B - audit' \
  < research/lmabo_adaptive_acquisition_20261209/gpfs_admission.py > /tmp/lmabo_archive_admission.json

python -m research.lmabo_adaptive_acquisition_20261209.gpfs_admission \
  compare --report /tmp/lmabo_archive_admission.json
```
