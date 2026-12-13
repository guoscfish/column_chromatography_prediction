"""Show five reset one-step experiments without connecting them into a trajectory."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE=Path(__file__).resolve().parent
METRIC="combined_normalized_rmse"
SEEDS=[157,887,2357,6101,12203]
STAGES=[333,365,397,429,525]


def table(name):
    with (HERE/f"{name}.csv").open() as f:
        return [r for r in csv.DictReader(f) if r.get("metric",METRIC)==METRIC]


def draw(pairs,summary,loo):
    fonts={f.name for f in font_manager.fontManager.ttflist}
    family=next((font for font in ("PingFang SC","Noto Sans CJK SC","PingFang HK",
                      "Microsoft YaHei","Arial Unicode MS") if font in fonts),"sans-serif")
    plt.rcParams.update({"font.family":family,"font.size":10.5,"axes.unicode_minus":False})
    ink,gray="#18354A","#496474"
    colors=["#366290","#409792","#6C60AD","#B44F1B","#918441"]
    fig,axes=plt.subplots(1,2,figsize=(13.4,5.3),gridspec_kw={"width_ratios":[1.18,1]})
    fig.subplots_adjust(top=.72,bottom=.204,left=.104,right=.905,wspace=.32)
    fig.text(.018,.909,"在同一 Scientific 状态，下一批改用 IVR 的效果",size=18,weight="bold",color=ink)
    fig.text(.018,.838,"横轴为开发集 NRMSE 差（N − S）。负值表示下一批直接用 IVR 后误差更低。",color=gray)
    labels=[f"L{x} → {x+32}" for x in STAGES]
    for i,ax in enumerate(axes):
        ax.axvline(0,color="#5E7789",zorder=1,lw=1.05)
        ax.grid(axis="x",color="#E0E7E9",lw=.8,zorder=-1)
        ax.set_yticks(range(5),labels if not i else [""]*5)
        ax.set_ylim(4.54,-.54)
        ax.axhspan(1.5,2.5,color="#EAF4F5",zorder=-2)
        ax.tick_params(length=0,pad=6,colors=gray)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        for s in ax.spines.values():
            s.set_visible(False)
    a,b=axes
    a.set_title("五个 seed 的单步差",loc="left",color=ink,weight="bold",size=13,pad=11)
    b.set_title("配对均差及五个留一均差的范围",loc="left",color=ink,weight="bold",size=13,pad=11)
    p={(int(row["seed"]),int(row["start"])):float(row["N_minus_S_"+METRIC]) for row in pairs}
    for j,seed in enumerate(SEEDS):
        a.scatter([p[seed,s] for s in STAGES],[k+(j-2)*.133 for k in range(5)],
                  s=34,c=colors[j],label=str(seed),lw=.5,edgecolor="white",zorder=2)
    a.text(1.03,1.04,"N 胜数",transform=a.transAxes,color=gray)
    b.text(1.03,1.04,"全组均差",transform=b.transAxes,color=gray)
    for i,start in enumerate(STAGES):
        row,=[r for r in summary if int(r["start"])==start]
        leave=[float(r["mean_difference"]) for r in loo if int(r["start"])==start]
        est=float(row["mean_difference"])
        b.plot([min(leave),max(leave)],[i,i],color="#75A3A8",lw=2.4,zorder=2,solid_capstyle="round")
        b.scatter(leave,[i]*5,s=18,color="#75A3A8",lw=0,zorder=3)
        b.scatter([est],[i],s=53,marker="D",color="#07595F",edgecolor="white",lw=1,zorder=4)
        a.text(1.03,i,f"{row['N_wins']}/5",transform=a.get_yaxis_transform(),color=ink,va="center")
        b.text(1.03,i,f"{est:+.4f}",transform=b.get_yaxis_transform(),color=ink,va="center")
    fig.legend(*a.get_legend_handles_labels(),ncol=5,loc="upper right",bbox_to_anchor=(.987,.964),
               frameon=False,columnspacing=.95,handletextpad=.15)
    fig.text(.018,.048,"每一行都重新从全程 S 的真实状态出发。阴影为新增的 L397 起点。两图横轴刻度不同，右图的范围描述敏感性。",color=gray,size=10)
    fig.savefig(HERE/"paired.png",dpi=160,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    draw(table("paired"),table("summary"),table("leave_one_out"))
