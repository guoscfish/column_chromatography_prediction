"""Visual comparison of fixed weighting and additive error contributions."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from summarize import HERE, read, ARMS, BUDGETS, PAIRS
from pathlib import Path


def main():
    font="Noto Sans CJK SC"
    for path in ("/System/Library/Fonts/STHeiti Medium.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
            font=font_manager.FontProperties(fname=path).get_name()
            break
    fg,muted,grid="#193047","#476377","#dbe4eb"
    plt.rcParams.update({"font.family":["DejaVu Sans",font],"font.size":10,
                         "text.color":fg,"axes.labelcolor":muted,"xtick.color":muted,"ytick.color":muted})
    fig,axes=plt.subplots(2,2,figsize=(13.5,8.0),dpi=155,gridspec_kw={"height_ratios":[1.36,1]})
    fig.subplots_adjust(left=.106,right=.968,wspace=.255,hspace=.55,bottom=.143,top=.795)
    fig.text(.034,.936,"开发集按行与按分子等权的学习曲线",size=18,weight="bold")
    fig.text(.034,.879,"五个 seed 的均值。下方两层按 L333 固定，逐轮贡献之和等于当轮总体误差差值。",size=11,color=muted)
    palettes=dict(N="#195c92",S="#c16627",S1N="#9274a8",S3N="#00735c",S6N="#aa3f62")
    styles=dict(N=(0,(4,2)),S=(0,(1,1)),S1N="-.",S3N="-",S6N=(0,(6,1)))
    curves=read(HERE/"mean_curves.csv")
    terms=read(HERE/"contribution_summary.csv")
    seen,unseen="#2b719b","#d38a31"
    for j,(w,title) in enumerate((("row","每行等权"),("macro","每种分子等权"))):
        top,bot=axes[:,j]
        for ax in (top,bot):
            ax.set_axisbelow(True)
            ax.tick_params(length=0,pad=6)
            for spine in ax.spines.values():
                spine.set_visible(False)
        for arm in ARMS:
            curve=[r for r in curves if (r["group"],r["weighting"],r["arm"])==("all",w,arm)]
            top.plot(BUDGETS,[float(r["mean"]) for r in curve],color=palettes[arm],ls=styles[arm],
                     lw=2.5 if arm=="S3N" else 1.85,marker="o",ms=3.8,label=arm,zorder=4 if arm=="S3N" else 2)
        top.set_title(title,size=14,weight="bold",color=fg,pad=12)
        top.set_xticks(BUDGETS)
        top.set_ylim(.348,.842)
        top.set_xlim(324,662)
        top.grid(axis="y",color=grid)
        top.set_xlabel("已标记行数")
        if j==0:
            top.set_ylabel("开发集 NRMSE")
        bot.grid(axis="x",color=grid)
        bot.axvline(0,color=fg,lw=.85)
        for i,(a,b) in enumerate(PAIRS):
            x={r["component"]:float(r["mean"]) for r in terms if r["weighting"]==w and r["omit"]==""
               and r["left"]==a and r["right"]==b}
            for k,y,col in (("seen",i-.16,seen),("u_only",i+.16,unseen)):
                bot.barh(y,x[k],height=.26,color=col)
            bot.scatter(x["total"],i,s=59,marker="D",color=fg,zorder=4,edgecolor="white",linewidth=.8)
            bot.text(.028,i,f'{x["total"]:+.5f}'.replace("-","−"),ha="left",va="center",size=10.5,weight="bold")
        bot.set_xlim(-.056,.043)
        bot.set_ylim(2.54,-.54)
        bot.set_yticks([0,1,2],[f"{a} − {b}" for a,b in PAIRS],size=10.5)
        bot.set_xticks([-.05,-.03,-.01,0,.01,.02],["−.05","−.03","−.01","0","+.01","+.02"])
        bot.set_xlabel("对总体 AULC 差的贡献")
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=5,loc="upper right",
               bbox_to_anchor=(.985,.974),frameon=False,columnspacing=1.2)
    fig.legend(handles=[Patch(color=seen,label="L333 已见"),Patch(color=unseen,label="仅 U0 可见"),
                Line2D([],[],ls="none",marker="D",color=fg,label="总体差")],ncol=3,
               bbox_to_anchor=(.54,.43),loc="upper center",frameon=False,columnspacing=2)
    fig.text(.034,.026,"负值表示左侧策略误差较低。仅 U0 可见代表起点尚未标记，之后可能入选。开发集中没有训练池完全未见的分子。",size=10,color=muted)
    fig.savefig(HERE/"strata.png",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
