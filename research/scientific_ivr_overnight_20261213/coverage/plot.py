"""Paired empirical effects. Panels use separate units and fixed historical strata."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
FONTS = {f.name for f in font_manager.fontManager.ttflist}
font = next(name for name in ("PingFang SC","PingFang HK","Noto Sans CJK SC","Arial Unicode MS") if name in FONTS)
plt.rcParams.update({"font.family":font, "font.size":11, "axes.unicode_minus":False})
ink, gray, old, new = "#15334A","#456271","#9A691E","#087875"


def table(name):
    with (HERE/f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


rows = [r for r in table("paired") if r["metric"]=="combined_normalized_rmse"]
regions = {r["group"]:r for r in table("development") if r["seed"]=="6101"}
fig, axes = plt.subplots(1,2,figsize=(13.5,5),gridspec_kw={"width_ratios":[1.1,1]})
fig.subplots_adjust(left=.067,right=.975,top=.722,bottom=.20,wspace=.36)
fig.text(.015,.914,"保留分子组合，替换全部 32 个条件行",size=19,color=ink,weight="bold")
fig.text(.015,.848,"两臂都按 IVR 选择替换行。每个点为同一开发集上 S 减 N 的实测差，负值表示 S 误差更低。",size=11,color=gray)
handles = [Line2D([],[],marker="o",ls="",color=old,markersize=7),Line2D([],[],marker="D",ls="",color=new,markersize=6)]
fig.legend(handles,["原始 S − N","换行 S′ − N′"], loc="upper right",bbox_to_anchor=(.975,.966),frameon=False,ncol=2)
for a in axes:
    a.axvline(0,color="#547283",lw=1,zorder=1)
    a.grid(axis="x",color="#DCE4E7",lw=.7,zorder=-1)
    a.tick_params(colors=gray,length=0,pad=5)
    for spine in a.spines.values():
        spine.set_visible(False)


def draws(a,labels,x,y,ndigits,title):
    joint = x+y+[0.0]
    span = max(joint)-min(joint)
    a.set_xlim(min(joint)-.15*span,max(joint)+.15*span)
    a.set_ylim(len(x)-.5,-.53)
    a.set_yticks(range(len(x)),labels,color=ink)
    a.set_title(title,loc="left",color=ink,size=13,weight="bold",pad=9)
    for i,(left,right) in enumerate(zip(x,y)):
        a.plot([left,right],[i-.07,i+.07],lw=1.6,color="#BDCAD2",zorder=2)
        off = .244 if len(labels)==5 else .18
        for val,j,color,marker,shift in [(left,i-.07,old,"o",-off),(right,i+.07,new,"D",off)]:
            a.scatter([val],[j],s=39,color=color,edgecolor="white",lw=.8,marker=marker,zorder=3)
            a.text(val,j+shift,f"{val:+.{ndigits}f}",size=9,color=color,ha="center",va="center")


axes[0].axhspan(2.54,3.46,color="#EFF6F7",zorder=-2)
draws(axes[0],[r["seed"] for r in rows], [float(r["S_minus_N"]) for r in rows],
      [float(r["Sprime_minus_Nprime"]) for r in rows], 4, "五个 seed 的 L365 NRMSE 差")
order = ["tail_S_only","other_than_tail_S_only","all"]
draws(axes[1],["初始难例 11 行","其余 405 行","全部 416 行"],
      [-float(regions[k]["N_minus_S"]) for k in order],[-float(regions[k]["Nprime_minus_Sprime"]) for k in order],
      2,"6101 的归一化平方误差和差")
fig.text(.015,.042,"右图的 11 行为初始误差最高 42 行中，仅原 S 首批覆盖对应分子的记录。该事后分组未用于选点。",size=10,color=gray)
fig.savefig(HERE/"paired.png",dpi=165,facecolor="white")
