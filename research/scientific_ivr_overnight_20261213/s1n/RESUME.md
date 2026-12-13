# L365 切换的复核与恢复

[合同](CONTRACT.md) · [固定来源](origins.json) · [历史核查 EIAS](logs/eias.json) · [历史核查 IDT](logs/idt.json) · [重开与五组入场检查](logs/audit.log) · [首步验收](logs/pilot.json) · [物理 1 卡](evidence/logs/lane1.log) · [物理 0 卡](evidence/logs/lane0.log)

两台服务器分别在既有研究目录中筛查 fit_receipt.json，比较 seed、L365 有序标签摘要和权重。每台都只找到五份原 Task D B，均无该 L365 分支的 N 选点 bank。搜索范围见 find_origin.py，未将两台服务器的同源档案视为独立重复。绑定来源时检查 L333 和 L365 的原始训练文件、初始化、权重和有序 L/U，重新验证 S 的正式提议、选择和揭示。后续沿用 12 日的 switch_continue 训练循环及 PairedTrajectory，每一次均重新计算对当前 U 的 Gradient-IVR。新入口只改变允许的来源和开始轮号。原 runner 仅接受 L493 短窗前缀。

## 本地复算

仓库根目录下，在安装有 NumPy 2、pandas、Matplotlib 和中文字体的 Python 中执行。

```sh
O=research/scientific_ivr_overnight_20261213
python -m unittest -v research.scientific_ivr_overnight_20261213.s1n.test_branch
python "$O/s1n/analysis.py"
python "$O/s1n/plot.py"
python "$O/check_cost.py"
```

## EIAS

服务端已部署在同名研究路径。下列只读复核重新检查全部实物文件，包括训练权重及 45 个 bank 的有序贪心结果和首末代理风险，输出应与 [verified.json](verified.json) 一致。每轮的回执、副本、合同和计时已保存在 [evidence](evidence/)。

```sh
cd /1/column_chromatography_prediction/scientific_ivr_overnight_20261213/s1n
X=launch/research/scientific_ivr_overnight_20261213/s1n
bash "$X/run.sh" verify --complete
```

只有中断且尚有合格的未完成任务需要下列恢复步骤。已封存的终点会跳过。每个 seed 只在同一已桥接设备上继续，部分训练残留要先检查 intent 和模型，不进行自动重训。

```sh
bash "$X/run.sh" smoke
for seed in 157 887 2357 6101 12203; do bash "$X/run.sh" audit "$seed" || exit 1; done
bash "$X/lane.sh" 1 pilot && bash "$X/run.sh" verify
bash "$X/lane.sh" 1 157 887 6101
bash "$X/lane.sh" 0 2357 12203
```
