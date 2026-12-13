"""Plot seed-wise gaps on one common scale without averaging across interventions."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent


def render(rows):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((n for n in ("PingFang SC","Noto Sans CJK SC","PingFang HK",
                  "Microsoft YaHei","Arial Unicode MS") if n in fonts),"sans-serif")
    plt.rcParams.update({"font.family":family,"font.size":11,"axes.unicode_minus":False})
    ink,muted,before,after = "#19374C","#4C6475","#985923","#006C76"
    fig,axes = plt.subplots(1,2,figsize=(13,5.2),sharex=True)
    fig.subplots_adjust(top=.724,bottom=.20,left=.08,right=.935,wspace=.39)
    fig.text(.022,.907,"只改 32 行的追加顺序，保持样本集合不变",size=18,weight="bold",color=ink)
    fig.text(.022,.842,"各点为同一 seed 的 L365 开发集 NRMSE 配对差。负差表示 Scientific 一侧误差较低。",color=muted)
    handles = [Line2D([],[],marker=m,color=c,ls="",markersize=7) for m,c in (("o",before),("D",after))]
    fig.legend(handles,["原始顺序","按 U0 位置升序"],ncol=2,loc="upper right",bbox_to_anchor=(.99,.97),
               frameon=False)
    names = ("S_minus_N","Sprime_minus_Nprime")
    lo,hi = min([0]+[float(r[f"{o}_{name}"]) for r in rows for name in names for o in ("original","ascending")]),max(
            [0]+[float(r[f"{o}_{name}"]) for r in rows for name in names for o in ("original","ascending")])
    span = max(.01,hi-lo)
    for ax,label,name in zip(axes,("原选实验行    S − N","同分子换条件    S′ − N′"),names):
        ax.set_title(label,loc="left",weight="bold",size=13,color=ink,pad=12)
        ax.set_xlim(lo-.08*span,hi+.08*span)
        ax.set_ylim(4.52,-.52)
        ax.set_yticks(range(5),[r["seed"] for r in rows])
        ax.axvline(0,color="#738B9A",lw=.95,zorder=1)
        ax.axhspan(2.54,3.46,color="#EDF5F6",zorder=-2)
        ax.grid(axis="x",color="#DCE4E7",lw=.7,zorder=-1)
        ax.tick_params(colors=muted,pad=6,length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(1.02,1.036,"升序差值",color=muted,ha="left",transform=ax.transAxes,size=10)
        for i,r in enumerate(rows):
            a,b = (float(r[f"{order}_{name}"]) for order in ("original","ascending"))
            ax.plot([a,b],[i-.095,i+.095],color="#A4B5BD",lw=1.5,zorder=2)
            for x,y,marker,color in ((a,i-.095,"o",before),(b,i+.095,"D",after)):
                ax.scatter(x,y,marker=marker,color=color,s=48,edgecolor="white",lw=.8,zorder=3)
            ax.text(1.02,i,f"{b:+.4f}",color=after,ha="left",va="center",size=10,
                    transform=ax.get_yaxis_transform())
    fig.text(.022,.052,"两图共用同一横轴。两侧均保留各自有序 L333、训练初始化和训练随机种子。阴影标出 6101。",size=10,color=muted)
    fig.savefig(HERE/"paired.png",dpi=165,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    with (HERE/"paired.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["metric"]=="combined_normalized_rmse"]
    assert [r["seed"] for r in rows]==["157","887","2357","6101","12203"]
    render(rows)
