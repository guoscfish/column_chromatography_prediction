# 12 月 13 日追加研究复核

研究状态已结案。只读资格与历史核对沿用 [12 日档案](../scientific_ivr_complementarity_20261212/ARCHIVE.md)。06:01 北京时间再次核对 main 为 5f2d3f86，研究分支为 530ca6e5。以下命令在仓库根运行，默认只使用已下载的汇总文件。Python 3.11 环境需具有本项目相关依赖。绘图需要支持中文的 Matplotlib。完整工作区含先前研究目录和历史档案，部分研究目录尚未被 Git 跟踪。

## 不触发派单的验证

```bash
O=research/scientific_ivr_overnight_20261213
PY="$HOME/miniforge3/envs/fish/bin/python"
(cd "$O" && shasum -a 256 -c SHA256SUMS)
PY="$PY" bash "$O/test.sh"
```

35 项组合单测及 3 项独立 Sol 修订单测通过。verify_offline.py 同时比对原研究发布清单中的全部摘要、275 个节点、45 份新训练绑定、完整曲线积分、Sol 缺失下界、19 笔扣款和技术重复。它不读取密钥，不访问测试标签。[最后一次执行日志](logs/offline_tests.log) · [原研究文件核对](logs/original_sha.log)

以下可复算衍生结果。需要 NumPy 2、pandas 和 Matplotlib。复算会重新生成本研究中的相应输出，若需保留发布版本，先在副本上执行。

```bash
export PYTHONPATH="$PWD"
PLOT="$HOME/miniforge3/bin/python"
"$PLOT" "$O/sol/analyze.py"
"$PY" "$O/sol/bound.py"
"$PLOT" "$O/s1n/analysis.py"
"$PLOT" "$O/s1n/plot.py"
"$PY" "$O/s1n/thresholds.py"
"$PY" "$O/oracle.py"
"$PY" "$O/check_cost.py"
```

## 实物核对与中断记录

- EIAS 根目录为 `/1/column_chromatography_prediction/scientific_ivr_overnight_20261213`。训练全部完成，已检查两张卡空闲。大文件、完整模型、冻结答卷和梯度留在既有实验平台。没有启动常驻进程。
- [S1N](s1n/RESUME.md) 提供 CPU 回放与按卡恢复命令，原训练入口均已结合独占锁、intent 和已封存回执。其他子目录见 [Sol](sol/README.md)、[固定批次重复](repeats/README.md)、[换条件](coverage/README.md)、[D(Sol)](sol_revision/README.md)。
- Sol 服务器侧的 `cd /1/column_chromatography_prediction/scientific_ivr_overnight_20261213/sol && bash run.sh verify all 0` 核对最长真实前缀。Mac 侧在原私有账本仍可用时，可运行 `"$PY" "$O/sol_cost.py"` 只读原账本并重建脱敏费用表。禁止把私有账本和原始请求加入仓库。
- 初始出站与完成回执见 [157 首发](logs/sol_pilot.log)。[第一轮队列](logs/queue_01.log) 因返回总 token 超过指定上限停止，按[核销规则](TRANSPORT.md)保留异常、单独验证原始实扣和唯一回答。[恢复队列](logs/queue_02.log) 发生 6101 第三轮 SSE 终态错误。[最后队列](logs/queue_03.log) 仅对该未收到回答的同包作一次扣款已核实的重发，后续一次补丁仍未通过科学验收。在 Mac 上运行 sol_queue.py 会接触真实供应商，只读验证无需运行它。
- 6101 的 L429 为按合同终止的缺失值，[可行性下界](sol/results/gate_bound.json)已经排除全组继续。没有待自动恢复的训练，若另立补救实验应新建独立合同，不覆盖当前拒绝记录。
