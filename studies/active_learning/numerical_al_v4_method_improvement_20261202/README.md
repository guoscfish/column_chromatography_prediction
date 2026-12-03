# Numerical Active Learning V4

4g Row-level，五个固定 seed，L333/U2997，逐轮 B32，独立记录验证和同物理 GPU 的重训。V4 包含 Fixed-U0 Gradient-IVR、Latent Facility Location、Residual-aware Gradient-IVR 和 Chemical–Latent Fusion。

- [进度](PROGRESS.md) · [实际结果](RESULTS.md) · [推进决定](NEXT_STAGE_DECISION.md) · [计算台账](COMPUTE_LEDGER.json)
- [方法定义](METHOD_DEFINITIONS.md) · [文献依据](LITERATURE_AND_METHOD_RATIONALE.md) · [实现审计](IMPLEMENTATION_AUDIT.md) · [冻结配置](FROZEN_CONFIG.json)
- [硬件资格](HARDWARE_COMPATIBILITY.md) · [冻结状态诊断](FROZEN_STATE_DIAGNOSTICS.md) · [后验资格](POSTERIOR_QUALIFICATION.md)
- [PureLLM 行为](PURELLM_BEHAVIOR_ANALYSIS.md) · [机制分析](MECHANISM_ANALYSIS.md)

Phase A/B/D 已完成 120/75/5 次新拟合。完成回执、逐轮指标、九组五 seed 复核及图表见 [阶段结果](RESULTS.md)。从本目录可直接复核归档数据。

```bash
python supplement_phase_review.py --run-snapshot receipts/completed_v4 --analysis results --output /tmp/v4_phase_review.json
cmp /tmp/v4_phase_review.json supplement/phase_review.json
```

## 复现

在仓库根目录用含 CUDA 科学包的 Python，离线诊断可用 CPU。用实际 V3、Stage A 和归档报告路径运行。冻结状态输出到独立目录。

```bash
mod=studies.active_learning.numerical_al_v4_method_improvement_20261202
dir=studies/active_learning/numerical_al_v4_method_improvement_20261202
python -m pytest -q "$dir/tests"
for seed in 157 887 2357 6101 12203; do
  python -m "$mod.frozen" --v3 "$V3_TRAJECTORIES" --stage-a "$STAGE_A" \
    --published "$V3_PUBLISHED" --output "$FROZEN_REPLAY" --seed "$seed"
done
python -m "$mod.summarize_v4" --run "$V4_PAIRED_RUN" --output "$V4_ANALYSIS"
```

EIT 的 GPFS 根目录为 `/1/column_chromatography_prediction`。部署时让 `PYTHONPATH` 依次包含 V4 独立 source、已验证的历史 V3 release 和历史 worktree。把本目录放到 V4 source 下相同的相对路径。硬件资格由 `python -m "$mod.qualify_hardware" --help` 列出实参。该入口核对物理 UUID、归档脚本、训练源摘要并执行五个回放。

`launch_v4.sh` 接收 GPFS 根、已验证的历史 release 绝对路径、实时卡号和核对过的 UUID。它等待五种子冻结回执与硬件通行，依次运行 A、B、D。启动命令使用 `nohup`，运行与 PID 保存在 GPFS。恢复时使用相同配置、代码、硬件和结果路径，现有封存轮自动重载。单独运行每阶段使用 `python -m "$mod.run_v4" --help`。Phase C 的入口需要一份基于冻结阶段规则的 review 和已选 R 版本。

## V4 补充机制分析

补充工作以封存工件和本机 CPU 为输入。现有 A/B/D 的运行合同、队列和推进门槛保持原样。

- [FL 等权参考等价性证明](METHOD_DEFINITIONS.md) · [实现与归档审计](IMPLEMENTATION_AUDIT.md)
- [Fixed-reference IVR 的排序、近阈值和后期配对方案](FIXED_REFERENCE_IVR_MECHANISM.md)
- [Facility Location 的密度、远尾与预测区域](FACILITY_LOCATION_MECHANISM.md)
- [PureLLM 四阶段完整轨迹、同状态反事实和案例](PURELLM_LONGITUDINAL_MECHANISM.md) · [数值策略自有池信号](supplement/numeric_signals_stage.csv)
- [封存后复核与推进决定](NEXT_STAGE_DECISION.md) · [补充计算台账](SUPPLEMENT_COMPUTE_LEDGER.json)
