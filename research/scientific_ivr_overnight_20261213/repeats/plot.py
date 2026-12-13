"""Visualize sealed development contrasts, one row per outer seed."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

HERE=Path(__file__).resolve().parent
fonts={f.name for f in font_manager.fontManager.ttflist}
choices=["PingFang SC","PingFang HK","Noto Sans CJK SC","Microsoft YaHei","Arial Unicode MS","SimHei"]
plt.rcParams.update({"font.family":next(f for f in choices if f in fonts),"font.size":10,"axes.unicode_minus":False})
seeds=[157,887,2357,6101,12203]
base,muted="#173146","#496277"
members=[("#293d52","o","原成员 0"),("#007f78","s","成员 1"),("#c4641b","^","成员 2")]
data=pd.read_csv(HERE/"tables/paired.csv")
fig,axes=plt.subplots(2,3,figsize=(13,6.9))
fig.subplots_adjust(left=.074,right=.98,wspace=.27,top=.793,bottom=.116,hspace=.52)
fig.text(.026,.919,"固定选点后，策略间的误差差距如何随训练成员变化？",fontsize=17,weight="bold",color=base)
fig.text(.026,.87,"横轴为开发集 NRMSE 差，负值代表前一个策略误差更低。细线连接同一 seed 的最小和最大差值。",color=muted,fontsize=10.5)
for marker_id,(color,marker,label) in enumerate(members):
    x=.73+marker_id*.089
    fig.add_artist(plt.Line2D([x],[.93],marker=marker,ms=6,color=color,ls="none",transform=fig.transFigure))
    fig.text(x+.012,.93,label,va="center",color=muted)
panels=[
    (365,"S-N","首轮   S − N"),(365,"D-S","首轮   D − S"),(365,"D-N","首轮   D − N"),
    (461,"D-N","L429 后一步   D − N"),(557,"D-N","L525 后一步   D − N"),(653,"S3N-S6N","L653 固定终点   S3N − S6N")]
for ax,(target,contrast,title) in zip(axes.flat,panels):
    paired=data[(data.target==target)&(data.contrast==contrast)].pivot(index="seed",columns="member",values="delta").loc[seeds]
    if paired.isna().any().any() or paired.shape!=(5,3):
        raise ValueError("Incomplete technical repeats")
    lo=min(paired.min().min(),0)
    hi=max(paired.max().max(),0)
    pad=.08*(hi-lo)
    ax.set_xlim(lo-pad,hi+pad)
    ax.set_ylim(4.5,-.5)
    ax.axhspan(2.5,3.5,facecolor="#f1f6f8",zorder=-2)
    ax.set_title(title,loc="left",fontsize=12,color=base,weight="bold",pad=7)
    for y,seed in enumerate(seeds):
        row=paired.loc[seed]
        ax.plot([min(row),max(row)],[y,y],color="#9eb4be",lw=1.4,zorder=1)
        for m,(color,marker,_) in enumerate(members):
            ax.scatter(row[m],y+.13*(m-1),color=color,marker=marker,s=37,edgecolors="white",linewidth=.55,zorder=3)
    ax.set_yticks(range(5),labels=seeds,color=base)
    ax.xaxis.grid(color="#e3ebee",lw=.65,zorder=-1)
    ax.axvline(0,color="#768d9b",lw=.85)
    ax.tick_params(axis="both",length=0,pad=5)
    ax.tick_params(axis="x",labelsize=9,labelcolor=muted)
    for side in ax.spines.values():
        side.set_visible(False)
fig.text(.026,.026,"各面板按实测范围独立缩放，浅色行标记 seed 6101。成员仅改变初始化和训练随机性。最后一格只复核终点重训，选点历史固定。",color=muted)
fig.savefig(HERE/"repeats.png",dpi=160,facecolor="white",bbox_inches="tight",pad_inches=.18)
