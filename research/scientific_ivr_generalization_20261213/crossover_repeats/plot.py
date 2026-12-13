"""Within-seed technical replicate contrasts, with a single scale across both S anchors."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
SEEDS=[157,887,2357,6101,12203]


def main():
    with (HERE/"flips.csv").open() as f:
        data={(int(r["start"]),int(r["seed"])):r for r in csv.DictReader(f)}
    with (HERE/"headroom.csv").open() as f:
        gap={(int(r["start"]),r["members"]):float(r["room_over_fixed"]) for r in csv.DictReader(f)}
    fonts={f.name for f in font_manager.fontManager.ttflist}
    family=next((font for font in ("PingFang SC","Noto Sans CJK SC","PingFang HK",
                      "Microsoft YaHei","Arial Unicode MS") if font in fonts),"sans-serif")
    plt.rcParams.update({"font.family":family,"font.size":10.5,"axes.unicode_minus":False})
    ink,gray="#19394C","#4E6674"
    colors=["#A65414","#4582BD","#409889",ink]
    markers=["o","s","^","D"]
    fig,axes=plt.subplots(1,2,figsize=(13.5,5.8),sharex=True)
    fig.subplots_adjust(top=.733,bottom=.265,left=.071,right=.92,wspace=.38)
    fig.text(.018,.914,"固定同一批次，不同训练成员下的 IVR 与 Scientific",size=18,weight="bold",color=ink)
    fig.text(.018,.848,"横轴为开发集 NRMSE 差（N − S），负值有利于 IVR。每行在同一个 seed 内比较。",color=gray)
    handles=[Line2D([],[],marker=m,color=c,ls="",markersize=6.5) for m,c in zip(markers,colors)]
    fig.legend(handles,["原成员 0","成员 1","成员 2","三成员均差"],loc="upper right",ncol=4,
               bbox_to_anchor=(.99,.964),columnspacing=.95,handletextpad=.2,frameon=False)
    extent=max(abs(float(r[k])) for r in data.values() for k in ("m0","m1","m2"))*1.12
    for j,start in enumerate((397,365)):
        ax=axes[j]
        ax.set_xlim(-extent,extent)
        ax.set_ylim(4.54,-.54)
        ax.axvline(0,color="#5E7789",zorder=1,lw=1.05)
        ax.grid(axis="x",color="#E0E7E9",lw=.8,zorder=-1)
        ax.set_yticks(range(5),[str(s) for s in SEEDS])
        ax.tick_params(length=0,pad=6,colors=gray)
        ax.set_title(f"L{start} → L{start+32}"+("    主比较" if j==0 else "    次比较"),
                     loc="left",color=ink,weight="bold",size=13,pad=12)
        ax.text(1.02,1.04,"均差",transform=ax.transAxes,color=gray)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i,seed in enumerate(SEEDS):
            r=data[start,seed]
            if r["any_sign_change"]=="True":
                ax.axhspan(i-.47,i+.47,color="#FFF4E8",zorder=-2)
            v=[float(r[k]) for k in ("m0","m1","m2","all_mean")]
            ax.plot([min(v),max(v)],[i,i],lw=1.8,color="#A5B8C1",zorder=1)
            for k,y in enumerate([-.2,0,.2,0]):
                ax.scatter(v[k],i+y,s=45 if k<3 else 65,c=colors[k],marker=markers[k],
                           edgecolor="white",lw=.8,zorder=2+k*.1)
            ax.text(1.02,i,f"{v[-1]:+.4f}",transform=ax.get_yaxis_transform(),color=ink,va="center")
        left,right=gap[start,"m0"],gap[start,"all"]
        ax.text(.0,-.256,f"事后选择上界    原成员 {left:.4f}    三成员 {right:.4f}",transform=ax.transAxes,
                color=ink,fontsize=10.5)
    fig.text(.018,.042,"浅橙色行表示成员之间出现正负反转。上界先在每个 seed 内分别平均两臂的误差，再对比逐 seed 完美选择与最佳固定策略。",
             color=gray,size=10)
    fig.savefig(HERE/"paired.png",dpi=160,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
