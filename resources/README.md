# 受控4g资源

[manifest.json](manifest.json) 逐文件绑定原路径、Git blob、SHA256、字节数及固定来源提交。这里只迁移原字节，不重新生成 canonical 数据、图缓存、checkpoint、scaler 或划分。原始CSV仍在 [dataset](../dataset/README.md)，历史真值消费事实见 [登记](../configs/data_consumption_register.json)。

| 资源 | 用途与边界 |
| --- | --- |
| `4g/canonical.csv`、`graph_cache.pt` | 4,163行的权威数据及217个分子的原图缓存。Row adapter只解析七个公开X列；文件中的历史目标列不构成候选/test读取许可。 |
| `4g/data_metadata.json` | 原始4g SHA、单位换算、过滤和重复测量语义；保持原字节。 |
| `4g/partitions/row_seed_*.csv` | 五个真实Row seed的原始六列身份/角色文件，无目标列；333 L0、2,997 U0、416 validation、417 test。来源为固定main科学版本，与预精简归档逐字节相同。 |
| `4g/source_anchors/` | 三个既有权威4g source checkpoint及共享scaler、原row42划分。它们是历史全source训练锚点，**不是**本轮同seed/current-L的K3成员，也不能充当Row AL warm-start。三份旧scaler字节相同，manifest保留全部原身份。 |

真实执行须先把所需输入复制到Git工作树外的独立只读快照，并逐项核对SHA；运行配置显式提供快照路径。L0与validation目标、已冻结选点的标签收据另行授权；运行器拒绝工作树内资源及输出。`src/`不保存资源目录默认值。历史source scaler不替代由本轨迹L0和outer-train公开X得到的Row尺度。

## experiments收敛依据

收敛前为7组、47个跟踪文件、28,366,568B；新布局为13个科学资源（26,443,974B）加本说明与manifest。10个旧experiments路径对应8个资源（含三份同字节scaler合并），另从固定Git来源恢复5个真实Row划分。

| 原组 | 处置与原因 |
| --- | --- |
| `e0_4g_baseline` | canonical、图缓存、data metadata、seed42 checkpoint/scaler/row split迁入受控资源；历史README、配置、环境、曲线、指标、compound对照划分及逐行过程表由固定归档恢复。 |
| `e1_signal_qualification` | 保留seed525/1101权威checkpoint；三份source scaler复用相同字节；旧8g qualification配置、transfer成员manifest及已完成指标/曲线退出当前树。 |
| `d28_al_engineering` | 六个4g划分是L375（318训练+57验证），其余六个是8g；都不属于当前L333 Row协议，退出当前树，不能挪名冒充五seed Row划分。 |
| `e0_8g_transfer`、`g0_3_threshold_sensitivity` | 8g专用图缓存与阈值消融数据不由当前4g Row消费，退出；原始8g CSV及历史曝光事实继续保留。 |
| `e4_a2a_low_budget_preregistration` | 三个低预算迁移划分不由当前4g Row消费，退出。 |
| `data_audit` | 过程表和原报告由固定归档恢复。必要结论：原4g有4,243行，旧reader为4,229行，模型口径为4,163行；重复测量保留，1行负标签及8行t1>t2警告保留。单位为 `V_ml=t_raw*Flow_mL_min/1200`；阈值V1≤60、V2≤120 mL是历史实现规则，尚非已证物理边界。 |

每个退出文件仍有manifest中的固定恢复路径/blob/hash；这不等于ignored/private工件已备份。原main的路径、文件及实验状态不随独立重构工作树收敛而改变。物理清理只对独立B中确认空目录执行`rmdir`，不删除ignored或私有内容，不使用`git clean`。

## 离线核验与恢复

```sh
python -m pytest -q tests/test_resources.py tests/test_row_predictor.py
python tools/history_restore.py \
  --path docs/PROTECTED_ARTIFACTS.json \
  --path docs/data_consumption_register.json \
  --destination /private/tmp/column_original_resource_contracts \
  --output /private/tmp/column_original_resource_contracts.json
```

仅当本地缺少固定归档时先显式 `git fetch origin tag archive/framework-v2-pretrim-20261111`。用同一工具的重复`--path`可恢复manifest中任一原始文件；目标须为新的独立目录。两份原保护/消费合同的字节身份仍由 [archive配置](../configs/archive_manifest.json) 及本manifest绑定，新登记更新路径但不撤销历史曝光。

上述核验和恢复不训练、不调用provider、不解析U/test目标。完整真实训练与多轮回放资格见 [能力矩阵](../docs/CAPABILITY_MATRIX.md) 和 [等价报告](../docs/EQUIVALENCE_REPORT.md)。
