# 复核、部署和断点恢复

完整历史依赖在研究分支 `530ca6e5d`，主工作区的未跟踪档案已逐文件比对。脚本依赖原 GPFS 运行树、冻结 venv、SSH 主机指纹和服务器分配。不得在干净 main 下跳过上游档案验证。目录名、物理租约、GPU 编号和预算都以实际运行合同为准。原名为 A1 的 Scientific 续跑与另一个项目的 A1 agent 应分开。

### 只读检查

在仓库根执行。分析时使用本机已有 fish 环境。第一组复算只需研究分支、本目录收回的摘要和本机 Python。后面的 GPFS 复核要先确认线上历史运行树可用。

```bash
D=research/scientific_ivr_complementarity_20261212
P="$HOME/miniforge3/envs/fish/bin/python"
"$P" "$D/inventory.py"
"$P" "$D/curves.py"
"$P" "$D/plot_curves.py"
"$P" "$D/cost.py"
"$HOME/miniforge3/bin/python" "$D/revision_analysis.py"
"$P" "$D/test_curves.py"
"$P" "$D/revision_analysis_test.py"
"$P" -m research.scientific_ivr_complementarity_20261212.switch_test
"$P" "$D/mechanism/analyze.py"
"$P" "$D/mechanism/plot.py"
"$P" -m unittest research.scientific_ivr_complementarity_20261212.mechanism.test_mechanism
```

[旧实验回收](collect_v5.sh) 在 GPFS 用原发布清单核验全套文件，仅将聚合指标和摘要带回本地。 [新增结果回收](collect_new.sh) 调用两个独立核验模块，逐项核对硬件、选择、揭示、权重、实际重训及开发指标。验证路径只在比较阶段使用开发结果。需要重新回收时在仓库根运行以下命令。

```bash
R=/1/column_chromatography_prediction/scientific_ivr_complementarity_20261212
eit=(ssh -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o HostKeyAlgorithms=ssh-ed25519 -- "${EIAS_HOST:?set EIAS_HOST to the verified SSH alias}")
bash "$D/collect_v5.sh"
"${eit[@]}" "source $R/env.sh; CUDA_VISIBLE_DEVICES='' \"\$PY\" -" < "$D/archive_audit.py" > "$D/evidence/archives.json.tmp" && mv "$D/evidence/archives.json.tmp" "$D/evidence/archives.json"
bash "$D/collect_new.sh" --complete
```

### 本次 GPU 运行的顺序

现有线上发布在 `$R/release/research/scientific_ivr_complementarity_20261212`。原训练层来自现有 EIAS 部署，路径顺序见 [env.sh](env.sh)。新目录只部署本轮入口、检查程序和脚本。勿覆盖已绑定的程序。分支 530ca6e5d 旧代码在本轮保持只读。CPU 验收命令在 EIAS 运行，包含重放和暂存目录的无拟合恢复测试。

```bash
R=/1/column_chromatography_prediction/scientific_ivr_complementarity_20261212
source "$R/env.sh"
m=research.scientific_ivr_complementarity_20261212
export CUDA_VISIBLE_DEVICES=''
"$PY" -m "$m.revision_replay"
REVISION_GPFS_AUDIT=1 "$PY" -m "$m.revision_test"
for b in 429 525; do "$PY" -m "$m.revision_adapter" smoke --seed 157 --budget "$b"; done
"$PY" -m "$m.switch_smoke"
for s in 157 887 2357 6101 12203; do
  "$PY" -m "$m.switch_continue" --audit-only --seed "$s" --source "$SOURCE" \
    --short-root "$SHORT/counterfactual_s_origin" --output "$R/switch" \
    --admission "$SHORT/release_v3/research/lmabo_adaptive_acquisition_20261209/gpfs_admission_20261211.json" \
    --stage-a "$STAGE" --anchor-root "$FORMAL/trajectories"
done
```

### 已授权运行的恢复

下列是本轮命令记录。只在当前合同、同一物理卡、同一目录且仍有未用预算时恢复，完整结果只需上述验证。设备资格各 5 次，主分支上限 25，两个独立修订各 5。若某次中断在主模型拟合中，先检查 model 与 intent，不完整训练不得默认为免费重试。旧卡缺资格时本轮用原 hardware.py 做五 seed 全量复现，结果记录在 parity/UUID，切勿为已封存的任务在其他卡重复训练。

```bash
# 首次运行时才需要设备复现
bash "$R/bridge.sh" 0
bash "$R/run.sh" 0 check 157 525
bash "$R/run.sh" 0 switch 157 525
bash "$R/run.sh" 0 revision 157 429
bash "$R/bridge.sh" 1
bash "$R/run.sh" 1 revision 157 525
# 仅在两张设备均通过且原队列退出后，按已有文件续跑
touch "$R/dual_lanes"
bash "$R/queue.sh" 0 dual &
bash "$R/queue.sh" 1 dual &
wait
```

本次执行在第二张卡获准前先启用了 single 队列，已完成首批工作由 dual 队列跳过。切换主拟合分配为 GPU0 负责 157、887、2357，GPU1 负责 6101、12203。原单卡队列如遇已重新分给 GPU1 的任务，未封存时返回 75 并交还队列锁。该交接不会中断在跑的训练。双卡队列遵守同一节点锁与物理卡锁。GPU0 还负责 429 的全部 D 和 525 除 157 外的 D，GPU1 首先完成 525 的 157。仅恢复某节点可执行 `bash "$R/run.sh" 0 switch 2357 653` 或 `bash "$R/run.sh" 0 revision 887 525`。数字对 switch 表示目标预算，对 revision 表示决策起点。每个入口先核验历史和回执，研究臂无任何 API 调用。GPFS 上保留权重、索引、梯度及私密原答，本机保存聚合和决策审计。
