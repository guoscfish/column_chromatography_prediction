# 复核和中断恢复

研究目录为 `research/scientific_ivr_generalization_20261213`。各组件合同分别在启动相应拟合前固定。研究动机来自同组历史观察。没有第五种残差或融合实验补训，未调用历史测试评估。上游研究分支的代码和紧凑回执已纳入 main。原训练目录、模型和私密账本由获准的机器单独保存。以前两阶段的封存目录为 [12 日](../scientific_ivr_complementarity_20261212/)和 [13 日早先版本](../scientific_ivr_overnight_20261213/)。[分支与 880 个历史文件核验](logs/history.log)。

## Mac 离线复算

从仓库根目录运行。数值复核只需现有研究环境。下面没有付费请求、训练或标签访问。闭合后检查 SHA256SUMS 应在重写任何导出文件前做。各分项具体训练复核命令见对应说明，开发后处理不能用于选点。

```sh
G=research/scientific_ivr_generalization_20261213
PY="$HOME/miniforge3/envs/fish/bin/python"
(cd "$G" && shasum -a 256 -c SHA256SUMS)
PY="$PY" bash "$G/test.sh"
"$PY" -B "$G/opportunity.py"
"$PY" -B "$G/replicated_opportunity.py"
"$PY" -B "$G/proxy_rank.py"
"$PY" -B "$G/accounting.py"
"$PY" -B "$G/proposals/analyze.py"
"$PY" -B "$G/tails/summary.py"
"$PY" -B "$G/strata/verify_report.py"
"$PY" -B "$G/verify.py"
```

原 Mac 还可本机执行 `"$PY" -B "$G/proposals/cost.py"`，从私有日志重新提取调用和训练成本。公开表只保留哈希、计量与实验编号。相同模型、档位、主请求载荷和不同提供商响应 ID 均核查。无私有目录时直接审计已导出的表、训练摘要和整批评分。个人凭据及原始消息不进仓库。

## EIAS 只读复验

EIAS 工作目录在 `/1/column_chromatography_prediction`。用现有 SSH 身份及已保存主机指纹，沿用 12 日的 `env.sh`、原项目依赖、正式设备桥接。IDT 仅做档案比对。禁止在审计会话使用候选真值、测试评估入口或模型训练。下文用 EIAS_HOST 表示已配置的 SSH 别名，IDT_HOST 指向 IDT。

```sh
O=research/scientific_ivr_overnight_20261213
R=/1/column_chromatography_prediction/scientific_ivr_generalization_20261213
ssh "$EIAS_HOST" "bash $R/proposals/worker/replay.sh all"
ssh "$EIAS_HOST" "bash $R/tails/replay.sh all" < "$O/s1n/tables/curves.csv" > /tmp/4g-validated-tails.json
```

前者对每个 seed、每个 draw 重新运行原 Scientific 验证器，核验全批 IVR 分数、成员 0 训练回执、来源和后继顺序、预测及 checkpoint，已有封存对象只允许字节一致。后者借助原受限标签接口，仅在组内读取 416 条 validation 的真实值，返回聚合量。计算顺序和选点进程隔离。

## 双提议队列

新请求与已核验 Task D B 的首轮提供商消息逐字节相同。A、B 各有独立的信封和物理请求身份。任一科学验证不合格只按原规则允许一次定向补丁。两臂均到达终态才可封存评分并按顺序训练。服务器没有付费网关凭据。模型固定 gpt-6.2-sol/max。首组 157 使用 [初始启动脚本](proposals/logs/run_pilot.sh)，其后为避免计算任务争锁，在 [启动脚本](proposals/worker/run.sh) 的训练命令外层加上 GPU 1 排队锁，内部保留独占物理锁。设备、选点和训练程序不变。

仅在未完成且仍在授权期、已确认没有活动队列时，才执行下面的恢复入口。它可能对尚未派出的请求真实付费。令牌总量异常沿用[已有核销规则](../scientific_ivr_overnight_20261213/TRANSPORT.md)。停止的请求先核验同一笔扣费及原始响应。禁止通过删除目录、复制另一轨迹、刷新授权或补抽来消除失败。已有完整回执走不可变缓存。若只有训练 intent 或部分权重，先在原卡核对训练日志和权重，不能自动重开。

```sh
export PYTHONPATH="$PWD"
caffeinate -i "$HOME/miniforge3/envs/fish/bin/python" -B -u -m research.scientific_ivr_generalization_20261213.proposals.queue_pair
```

[重排实验](order/README.md) · [分子分层](strata/README.md) · [独立数据边界](split/README.md) · [核对照合同](kernel/CONTRACT.md) · [三轮跟进](kernel_curve/CONTRACT.md) · [切换补点](crossover/CONTRACT.md) · [双提议](proposals/PROTOCOL.md) · [技术重复](proposal_repeats/CONTRACT.md) · [初始高误差区](tails/CONTRACT.md)


## 整体验收

[离线日志](logs/tests.log)包含 77 项单测、成员复核、已部署程序的散列、历史文件、分层分解、25 个配对状态、独立续跑及增量成本检查。三成员汇总把本次补齐的 [L365 与 L397 共 60 项](crossover_repeats/tech.csv)接到原 [L333、L429 和 L525](../scientific_ivr_overnight_20261213/repeats/tables/fits.csv)中 S、N 两臂的 90 项。每组的成员 0 都要与原始单步表对齐。每次删除完整 seed 后重新取相应阶段的最佳固定臂。图形可用带 Matplotlib、NumPy 及中文字体的 Python 执行 [stage_summary.py](stage_summary.py) 重建。只读复验优先使用 test.sh。脚本 checksums.py 仅输出当前目录清单，不能用重建清单代替对原清单的比对。
