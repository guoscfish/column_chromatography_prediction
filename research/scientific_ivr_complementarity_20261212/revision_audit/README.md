# 三次独立干预的复现审计

本目录中的 `L*/seed_*/decision.json` 仅有决策和证据摘要，未导出答卷、密钥或候选标签。完整科学理由、原始请求、答卷、修复、结构化比较和梯度矩阵仍在 GPFS。用 `revision_replay.paths()` 可按起点和 seed 定位。回放器只读历史目录，在本轮新目录写一次性回执。原 `run_b.py` 绑定 L333、原设备和首轮拟合。新入口直接调用原 `BatchEvaluator`、`build_dependencies`、`choose_d`、`apply_changes`、原科学验证器和原 `PairedTrajectory`，保留原约束、槽位、枚举与并列规则。

| 起点 | S 来源 | 同状态的 N 来源 | D 结果来源 |
|---|---|---|---|
| L333 | Task D B 第 0 轮 | Task D A 第 0 轮 | 旧研究 b 的 D L365 |
| L429 | a 的 pure 第 3 轮，含 2357 | phase0b 的 counterfactual_s_origin 第 3 轮 | 本轮 L461 |
| L525 | a 的 pure 第 6 轮，2357 取 a_recovery_2357 | 同一目录 switch 第 6 轮 | 本轮 L557 |

三个起点均来自全程 S。L429 的历史 S 曲线保留 Task D 终点，a 与短窗 N 分别复制该终点作锚点，回执文件摘要因锚点元数据而不同。逐个核验来源回执、权重、有序 L/U、开发集索引、L333 尺度、训练和分割摘要；L525 另核验 handoff 和补救完成回执。决策路径只用有序 ID、历史请求及回复、既有 L 的观测、预测、声明的依赖、科学与数值批次、梯度矩阵。原始 provider 回复均重新经过当时的科学验证流程，包括既有的授权修复范围和支持的比较。实际使用的批次必须与接受回执完全同序。缺件、来源不一致或依赖缺失时拒绝拟合。

## 回放结论

- 五个 L333 有序批次、替换顺序、组大小、组内前后评分、全批评分、候选枚举次数及依赖处置均复现。最大评分绝对误差为 0。
- 15 个 S/N 状态都找到了原始梯度缓存，其输入绑定原 GPU、PyTorch 版本、权重、有序 L/U、投影参数和梯度源代码。逐元素检查用原尺度归一化后与选点工件一致。用冻结 bank 重跑原 Current-U IVR 后，15 个有序批次全部一致，完整代理增益最大绝对误差为 1.27 × 10⁻¹³ 以内。未提取新梯度。
- 15 份 D 决策均恰好移出 8 条。这是原正增益搜索的结果。无正增益时不修改的用例和低于 95% 的合法解均已通过单元测试。
- 已完成两次 seed 157 CPU smoke，仅加载并核验所需锚点、协议和决策。新增 API、GPU 及重训均为 0。单步效能只凭最终拟合回执判断，不能从这些决策推断。
- 初次回放调用旧部署中的 `primary_id` 时，其签名不支持 supplemental 前缀。之后按实际档案的 a / a1 命名显式绑定，原始提议保持不变。单元测试首次把旧 IVR 的 Python 列表当作数组，改用 `list()` 后全部通过。首轮运行和修复后的日志可在 `../logs/revision_*.log` 查阅。

## 复现命令

在服务器上以本轮部署为根。下列命令无训练和 API 调用，重新计算的决策必须逐字节匹配现有回执。

```bash
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
m=research.scientific_ivr_complementarity_20261212
CUDA_VISIBLE_DEVICES='' "$PY" -m "$m.revision_replay"
CUDA_VISIBLE_DEVICES='' REVISION_GPFS_AUDIT=1 "$PY" -m "$m.revision_test"
for b in 429 525; do
    CUDA_VISIBLE_DEVICES='' "$PY" -m "$m.revision_adapter" smoke --seed 157 --budget "$b"
done
```

若有授权余额和合格设备，在服务器执行 `bash "$R/run.sh" "$slot" revision "$seed" "$budget"`。每个起点必须先有 seed 157 的合格回执。只允许起点 429、525，每个 seed 和起点最多一个拟合。已有同序 S 批次可直接复用。未完成模型有残留时，先审计资源账本和原始工件，不自动重复训练。结果摘要在 `$R/revision/L*/seed_*/result.json`，训练和选择回执在同级 `trajectory`。复制到本地 `evidence/revision` 时保留两级目录，以便核对封存决策和来源。

完成训练后，可在 GPFS 以 `CUDA_VISIBLE_DEVICES='' "$PY" -m "$m.revision_verify"` 对每份单步新结果进行只读验收。将标准输出与同期回执一起同步至本地 `evidence/revision_verified.json`，分析脚本会核对决策、训练回执、结果摘要和未完成记录。验收器没有 GPU、API 或拟合成本。

在本研究目录用 Python 3.10+ 和 Matplotlib 3.7+ 执行 `python revision_analysis.py`、`python revision_analysis_test.py`。输出如下。

- `revision_results/paired_deltas.csv` 是单步对照精简表，`single_step.csv` 包含 V1、V2、回执、批次和评分信息。D_minus_S 和 D_minus_N 为 NRMSE 差，负值表示修订更好。real_gain 是起点 NRMSE 减去重训后 NRMSE，正值是改善。proxy 是完整批次 IVR 目标的风险下降，正值越大越好，与 NRMSE 的单位不同。
- `stage_differences.csv` 逐 seed 计算晚阶段差值减早阶段差值，负值说明 D 相对该对照的效果在晚阶段更好。
- `summary.csv` 和 `leave_one_seed_out.csv` 分别为全样本与逐一删除 seed 的统计。planned_n 为计划分母，n 为实际分母，缺失不填零。所有涉及 D 的比较只纳入该项有回执的配对。S、N 总均值及每项已完成的三方配对均值分列。improved_n 统计严格负差值，worst_degradation 为正向最大退化，若均不退化则为 0。对五个配对齐全的误差差值，bootstrap_lo 和 bootstrap_hi 枚举全部 5⁵ 次配对重采样并线性插值取 2.5% 和 97.5% 分位，仅用于描述稳定性。successes 记录三方同时获胜数或代理方向一致次数。
- `revision_stages.png` 用同一反双曲正弦横轴显示全部 seed，保留 6101 极端值，同时放大近零差值。
