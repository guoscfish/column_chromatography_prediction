"""Recreate the paired first-step contrasts and the 6101 development decomposition."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
fonts = {f.name for f in font_manager.fontManager.ttflist}
preferred = ["PingFang SC", "PingFang HK", "Noto Sans CJK SC", "Microsoft YaHei", "Arial Unicode MS", "SimHei"]
plt.rcParams.update({"font.family":next(f for f in preferred if f in fonts), "font.size":11, "axes.unicode_minus":False})
ink, muted, teal, rust = "#162f43", "#466174", "#087974", "#b54b22"
fig, ax = plt.subplots(1,2,figsize=(12,4.8), gridspec_kw={"width_ratios":[.92,1.1]})
fig.subplots_adjust(left=.075, right=.985, wspace=.40, top=.73, bottom=.22)
fig.text(.015,.91,"Scientific 首轮优势集中在 seed 6101 的少数开发行",fontsize=19,color=ink,weight="bold")
fig.text(.015,.844,"L333 → L365     S 为 Scientific PureLLM，N 为 Current-U Gradient-IVR。两图均以正数表示 S 误差更低。",color=muted)
all_scores = pd.read_csv(HERE/"oracle_per_seed.csv")
x = all_scores.query("start==333 and steps==1 and metric=='NRMSE'")
g = pd.read_csv(HERE/"aggregates/development.csv")
y = g.query("before=='N' and seed==6101 and axis=='initial_tail_by_coverage'").set_index("group")
order = ["tail_S", "tail_N", "tail_both", "tail_neither"]
others = y.loc[y.index.str.startswith("body_"),"gain_normalized_sse"].sum()
panels = [
    ("五个 seed 的首轮 NRMSE 差", x.seed.astype(str), -x.S_minus_N, (-.095,.385), "N − S，开发集 NRMSE", 4),
    ("6101 的归一化平方误差和差值", ["仅 S 覆盖 (11)","仅 N 覆盖 (4)","共同覆盖 (3)","均未覆盖 (24)","其余开发行 (374)"],
     [*y.loc[order,"gain_normalized_sse"], others], (-46,178), "N − S，归一化 SSE", 1)]
for a,(title,labels,values,lim,unit,digits) in zip(ax,panels):
    a.set_xlim(*lim)
    a.set_ylim(4.53,-.53)
    if a is ax[1]:
        a.axhspan(-.5,3.5,facecolor="#eff5f8",zorder=-2)
    a.barh(range(5),values,color=[teal if v>0 else rust for v in values], height=.45,zorder=3)
    a.set_yticks(range(5),labels,color=ink)
    a.set_title(title,fontsize=13,loc="left",color=ink,pad=10,weight="bold")
    a.set_xlabel(unit,labelpad=6,color=muted)
    for i,value in enumerate(values):
        offset = 4 if value>=0 else -4
        a.annotate(f"{value:+.{digits}f}",(value,i),xytext=(offset,0),textcoords="offset points",
                   ha="left" if value>=0 else "right",va="center",color=ink)
    a.tick_params(axis="both",length=0,pad=5)
    a.tick_params(axis="x",labelsize=9,labelcolor=muted)
    a.xaxis.grid(color="#dbe4e8",lw=.65,zorder=-1)
    a.axvline(0,color="#577282",lw=.8)
    for spine in a.spines.values():
        spine.set_visible(False)
fig.text(.015,.035,"右图浅色区为 L333 误差最高的 42 行，按同一分子在两个批次中的出现情况分组。括号为开发行数。分组仅用于事后分析。",color=muted,fontsize=10)
fig.savefig(HERE/"first_round.png",dpi=155,bbox_inches="tight",pad_inches=.16)
