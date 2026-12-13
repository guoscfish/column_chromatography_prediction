# S2N 续跑未启动

[预先固定的追加规则](../FOLLOWUP.md)在看到 157 试点后登记。五个 seed 的 [L397→429 单步复核](../crossover/README.md)显示 N 仅胜 2 组，五个留一均差有 3 个大于零。两项要求均未满足。因此只保留 [L429 的真实 SSN 前缀](../crossover/L397.csv)，没有后续 35 个拟合、梯度提取或 API 调用，不报告该路径的 L653 或 AULC。

| 去掉的 seed | 157 | 887 | 2357 | 6101 | 12203 |
|---|---:|---:|---:|---:|---:|
| 其余 N−S 均值 | +.042570 | +.035170 | +.002062 | −.022572 | −.012281 |

[续跑合同](CONTRACT.md)与[代码](train.py)已准备。五个 SSN L429 均在 CPU 上回放原梯度、校验已揭示的 96 行与其训练回执，并各恢复两次，模拟期间禁止拟合与新梯度。[本地规则判断](decision.json)与 [EIAS CPU 复核](gate.log)一致。[服务端门槛回执](gate.json)将 `eligible` 固定为 `false`，不允许后续训练。[成本账本](cost.json)仅用于记录本次未启动的续跑，SSN 的五次真实拟合已在上游计费。

[恢复日志](smoke.log) · [门槛与分解测试](test_guard.log) · [验收实现](verify.py) · [预备分析代码](analysis.py)

仓库根目录可只读复算门槛和测试。条件未达标时不运行后续分析或生成外推曲线。

```bash
M=research.scientific_ivr_generalization_20261213.s2n
python3 -B -m "$M.assess"
python3 -B -m unittest -v "$M.test_guard"
```
