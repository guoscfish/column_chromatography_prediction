# 从 Scientific L429 分叉续跑 Current-U

## 只读审计

原 `research/lmabo_adaptive_acquisition_20261209/numerical_short_window.py` 的起末轮号为 3 和 5。`collect_short_window.py` 只接收 L429、461、493 的完整回执，仅积分一个或两个步长。即使更改启动参数也无法据此得到 L653 的结果。为保留原结论与完成标记，两处均不改写。

EIAS 的 `lmabo_adaptive_acquisition_20261209/phase0b_20261211/counterfactual_s_origin` 内五份短窗回执对应五条仅含 round_03–05 的 N 分支。五份完成回执散列固定在 [switch_guard.py](switch_guard.py)。[switch_continue.py](switch_continue.py) 按以下顺序验证。

1. 校验 Task D 合同、原短窗程序、GPFS admission、V4 散列、训练程序和环境。通过原 `read_origin` 从正式随机锚点与 Task D B 的有序转移复原 S 三轮历史。
2. 要求短窗的第一个 checkpoint 恰好来自这一 L429。逐轮匹配权重 SHA、训练初始化、验证行、L/U 有序索引及历史 receipt。检验选择封存、揭示许可、U 到 L 的迁移。仅在迁移核验后恢复该轮已经揭示的观测，重算训练合同及早停记录。
3. 用原两份已按 L333 归一化的梯度 bank 在 CPU 上逐轮调用 V4 Current-U 贪心算法，核对 32 个有序 ID、起止 IVR 风险，风险绝对和相对容差均为 1e−10。未在 CPU 上重提梯度。锚点权重张量另按 checkpoint state hash 校验。
4. 只在新研究路径创建 `PairedTrajectory(first_round=5)`。L493 验证预测指标需与原短窗误差相差不超过 2e−7，实际 L493 指标引用原回执。后续从当前状态调用原 `select`、`reveal_next`、`fit_current`，在揭示前检查梯度来源、当前 U、B32 与 checkpoint 绑定。开发真值用于原训练、早停和复核。选点只使用原 Current-U 目标。L525 由新轨迹选点及重训产生。
5. 按 seed 串行锁和物理 GPU UUID 锁执行。重启复用已有选择、揭示、完整训练和结果回执。新步骤一旦建立 intent，就绑定源拟合及对应设备资格。未完整的主拟合会停止并保留现场，禁止自动再训练。任一 seed 最多五步。整个任务还需服从 [资源合同](CONTRACT.md)。

V3/V4 runner、V2 CUDA 与 gradients、Task D、sequential_runner 和旧短窗文件已逐个比对本地与 GPFS 散列。GPFS 使用原 `$A/deploy` 的 continuation.py，整文件散列 745d99db… 与本地 7807c941… 不同。实际使用的 `read_origin` 至下一函数声明两地 SHA-256 都是 `59548819913e242af6a545c319aed867a87b937ef421855c1bc0349373443697`。

## 已完成的离线核查

[五份审计回执](evidence/switch_audit) 记录各阶段散列和 GPU 来源。[五个 seed 的离线回放](logs/switch_replay.log) 全部通过，共复核 10 个 B32。[157 smoke](logs/switch_smoke.log) 复制临时只读输入，恢复原 L429→493，独立重建并二次打开 L493 锚点，逐值比对有序 L/U 与已经揭示的标签。测试用拦截器禁止启动拟合和梯度。另有 [8 个测试](logs/switch_unit.log) 检查分支混用、次序、引用池、重复 ID 与预算边界。五份本地 12 月 11 日短窗记录还原为规范序列化后，与 GPFS 五份原件 SHA 完全相同。五个 seed 在 L493 上的 S、N、S3N 均有各自不同的权重、有序 L、U 和训练回执，且开发支持与训练初始化一致。这些检查不表示效能提升。

## 复算与中断恢复

仓库根可直接执行标准库测试。

```sh
python3 -B -m unittest -v research.scientific_ivr_complementarity_20261212.switch_test
```

在获准的 EIAS 部署中，以下命令只做回放和检查，不创建主拟合或新 bank。

```sh
source /1/column_chromatography_prediction/scientific_ivr_complementarity_20261212/env.sh
M=research.scientific_ivr_complementarity_20261212
CUDA_VISIBLE_DEVICES="" "$PY" -m "$M.switch_smoke"
for seed in 157 887 2357 6101 12203; do
  CUDA_VISIBLE_DEVICES="" "$PY" -m "$M.switch_continue" --audit-only \
    --seed "$seed" --output "$R/switch" --source "$SOURCE" --stage-a "$STAGE" \
    --anchor-root "$FORMAL/trajectories" --short-root "$SHORT/counterfactual_s_origin" \
    --admission "$SHORT/release_v3/research/lmabo_adaptive_acquisition_20261209/gpfs_admission_20261211.json"
done
CUDA_VISIBLE_DEVICES="" "$PY" -m "$M.switch_verify"
```

[switch_verify.py](switch_verify.py) 在 CPU 上逐个复核已有的新增回执、梯度 bank 和有序 B32，仅公开汇总。追加 `--complete` 要求五条轨迹都到达 L653。若中断而预算和必要设备资格仍满足，沿用 [run.sh](run.sh)，以 `bash "$R/run.sh" 0 switch 157 525` 验证首步。其后用 `bash "$R/run.sh" "$slot" switch "$seed" 653` 恢复指定 seed，同一物理卡串行执行。需从现有训练账本核减剩余配额。不得另建根目录绕过既有 intent 或重新拟合。
