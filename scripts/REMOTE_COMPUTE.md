# QGeoGNN 远程运行

从仓库根目录执行。默认 SSH 别名为 `eit-hpc`，持久化路径为 `/1/column_chromatography_prediction`。更换实例时，将 `--host`、`--port`、`--remote-root` 或 `--base-python` 放在子命令之前。`--workspace` 可为新一轮代码建立独立工作目录，`--run-directory` 可选择不同的结果目录。

```bash
python3 scripts/remote_compute.py check
```

`environment/venv` 继承 Linux 镜像的 CUDA PyTorch。在同一基础镜像挂载原存储后可以直接检查并使用该虚拟环境。需要重建时，可从持久化 `wheels/` 离线安装。命令会保存 CUDA PyTorch 约束、安装输入及参数、运行时版本和 `pip freeze`。使用 `--no-deps` 安装本次核对过的、逐包固定版本的完整 wheel 清单时，能够保留实际验证过的 Mordred 与 NumPy、Gradio 与 pandas 组合。其元数据的版本约束与当前项目锁定版本有冲突。

```bash
python3 scripts/remote_compute.py env --offline --no-deps \
  --requirements /path/to/verified-linux-requirements.txt
```

## 同步真实基准输入

下例选择 Random 与 Hybrid32 冻结 L1005 的两个种子。同步清单可用相同规则添加其他种子。`--source` 包含本地 `src/` 中的 Python 源码，含未提交版本。其余输入逐个列出。同步按 SHA256 比较文件，远端有 rsync 时使用 rsync，缺少 rsync 时经 SSH 传输所选文件的 tar 流。远端工作目录记录 Git HEAD 与每个输入的实际 SHA256。运行期间若需改动代码，为新版本指定另一个 `--workspace`。

```bash
study=studies/active_learning/qgeognn_v2_row_sequential_b32
manifest=$(mktemp)
{
  printf '%s\n' \
    scripts/benchmark_qgeognn_cuda.py \
    scripts/studies/run_qgeognn_v2_row_sequential_b32.py \
    application/QGeoGNN.py application/utils.py \
    experiments/e0_4g_baseline/canonical_4g.csv \
    experiments/e0_4g_baseline/graph_cache_4g.pt \
    "$study/protocol.json" "$study/splits/split_manifest.json"
  for seed in 157 887; do
    printf '%s\n' "$study/splits/row_seed_$seed.csv"
    for method in random hybrid; do
      round="$study/runtime/seed_$seed/$method/round_21"
      printf '%s\n' "$round/input_contract.json" "$round/labeled_indices.npy" "$round/unlabeled_indices.npy"
    done
  done
} > "$manifest"
python3 scripts/remote_compute.py sync --source --manifest "$manifest"
```

只将研究输入路径加入清单。API 凭据、SSH 私钥、Git 配置、整份运行目录和 macOS Python 环境留在原处。共享代码或数据的符号链接应从其真实文件位置准备，工具会拒绝路径中的符号链接。

## 启动、监控和取回

下例用每张 GPU 各跑一个 Hybrid32 种子。`--gpus` 按顺序给每个种子分配一个运行槽位。种子超过槽位时，同一槽位上的后续种子依次启动。`0` 是单卡单槽，`0,1` 是双卡各一槽，`0,1,0,1` 是每卡双槽。`--timeout` 是单个种子的时限，按实例预计到期时间留出回收文件的余量。

```bash
python3 scripts/remote_compute.py launch --name hybrid-b-001 \
  --seeds 157,887 --gpus 0,1 --threads 2 --timeout 300 -- \
  -m scripts.benchmark_qgeognn_cuda --method hybrid --seed '{seed}' \
  --epochs 3 --output '{output}' --check-parity

python3 scripts/remote_compute.py status hybrid-b-001 --tail 12
python3 scripts/remote_compute.py pull hybrid-b-001 --into reports/runtime/hpc-hybrid-b-001
```

`benchmarks/<运行名>/seed_<seed>` 保存命令参数、GPU、开始与结束时间、进程退出码和 `console.log`。`{output}` 指向各自的输出目录。取回到新的本地目录可保留已有结果。活跃运行的日志会持续变化，最终取回应等到各个种子记录退出码。

当前正式 Random 与 Hybrid32 续跑入口要求原 Git 历史、旧轨迹工件、完全一致的 Python 和软件包版本，并写入其研究目录的固定 `runtime/`。当前 CUDA 基准入口使用独立结果目录进行验证。正式迁移需先通过原研究的预检查，确认其既有结果、恢复契约和设备一致性要求。
