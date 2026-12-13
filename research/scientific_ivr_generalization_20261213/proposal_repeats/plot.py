"""Plot blind-minus-random contrasts by training member and seed-level controls."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from rules import ROOT,SEEDS


def main():
    rows={int(r["seed"]):r for r in csv.DictReader((ROOT/"results/stability.csv").open())}
    valid=[r for r in rows.values() if r["complete"]=="True"]
    if not valid:
        raise SystemExit("No paired seed to draw")
    family="Noto Sans CJK SC"
    for path in ("/System/Library/Fonts/STHeiti Medium.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
            family=font_manager.FontProperties(fname=path).get_name()
            break
    fg,muted,grid="#163348","#496477","#dce5ed"
    plt.rcParams.update({"font.family":["DejaVu Sans",family],"font.size":10,
                         "text.color":fg,"axes.labelcolor":muted,"xtick.color":muted,"ytick.color":muted})
    fig,axes=plt.subplots(1,2,figsize=(12.8,5.7),dpi=155)
    fig.subplots_adjust(left=.085,right=.963,wspace=.27,bottom=.215,top=.653)
    fig.text(.03,.922,"两份 Sol/max 提议的整批选择与训练波动",size=17,weight="bold")
    fig.text(.03,.855,f"每组冻结相同的两份提议和揭示前已封存的选择。完整配对 {len(valid)}/5，各 seed 等权。",size=11,color=muted)
    specs=[[("chosen_minus_equal_m0","原训练","o","#1c6d8c"),("chosen_minus_equal_m1","重复 1","s","#c78626"),
            ("chosen_minus_equal_m2","重复 2","^","#875caa"),("chosen_minus_equal","三成员均值","D",fg)],
           [("chosen_minus_N","独立 IVR","o","#246b9e"),("chosen_minus_S","原 Astra","s","#af5b26"),
            ("chosen_minus_oracle","事后较优提议","D","#218273")]]
    titles=["盲选减等概率二选一","盲选减各对照的三成员均值"]
    for j,(ax,group,title) in enumerate(zip(axes,specs,titles)):
        series={key:[float(r[key]) for r in valid] for key,*_ in group}
        values=[x for col in series.values() for x in col]
        lo,hi=min([-.005,*values]),max([.005,*values])
        margin=(hi-lo)*.09
        ax.set_xlim(lo-margin,hi+margin)
        ax.set_ylim(5.55,-.55)
        ax.set_title(title,pad=42,color=fg,size=13,weight="bold")
        ax.axhspan(4.5,5.5,color="#eef5f8",zorder=0)
        ax.axvline(0,lw=1.15,color=muted,zorder=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=grid)
        ax.set_yticks(range(6),[str(s) for s in SEEDS]+["均值"])
        ax.tick_params(length=0,pad=5)
        for edge in ax.spines.values():
            edge.set_visible(False)
        for i,s in enumerate(SEEDS):
            if rows[s]["complete"]!="True":
                ax.text((lo+hi)/2,i,"缺配对",color=muted,ha="center")
        handles=[]
        offsets=[-.26,-.085,.085,.26] if j==0 else [-.23,0,.23]
        for (key,label,marker,color),offset in zip(group,offsets):
            handles.append(Line2D([],[],marker=marker,color=color,linestyle="none",ms=6.5,label=label))
            for i,s in enumerate((*SEEDS,None)):
                if s is None:
                    v=mean(series[key])
                elif rows[s]["complete"]=="True":
                    v=float(rows[s][key])
                else:
                    continue
                ax.plot([0,v],[i+offset,i+offset],lw=1.1,color=color,alpha=.65,zorder=2)
                ax.scatter(v,i+offset,c=color,marker=marker,s=47 if i==5 else 32,zorder=3)
        ax.legend(handles=handles,ncol=len(group),loc="upper center",bbox_to_anchor=(.5,1.145),
                  frameon=False,handletextpad=.25,columnspacing=.9)
        ax.set_xlabel("L365 开发集 NRMSE 差值")
    fig.text(.03,.048,"负值表示盲选误差较低。两图横轴范围不同。事后较优提议按两臂各自三成员均值取小，只作效果上界。",color=muted,size=10)
    fig.savefig(ROOT/"results/comparison.png",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
