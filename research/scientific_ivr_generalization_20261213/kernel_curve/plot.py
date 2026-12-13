"""Actual three-round curves with a separate panel for each outer split."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
fonts={f.name for f in font_manager.fontManager.ttflist}
options=["PingFang SC","PingFang HK","Noto Sans CJK SC","Microsoft YaHei","Arial Unicode MS","SimHei"]
plt.rcParams.update({"font.family":next(x for x in options if x in fonts),"font.size":10})
dark,muted="#19344c","#445f71"
colors={"S":"#bc5828","N":"#243d51","I":"#007675","C":"#664cb4"}
markers={"S":"o","N":"s","I":"^","C":"D"}
labels={"S":"Scientific P0","N":"Gradient-IVR","I":"分子截距","C":"固定名额选 EA"}
data=pd.read_csv(HERE/"tables/curves.csv")
fig,axs=plt.subplots(2,3,figsize=(12.8,7))
fig.subplots_adjust(left=.072,right=.98,wspace=.28,top=.775,bottom=.118,hspace=.59)
fig.text(.025,.918,"沿各自真实轨迹完成三轮选点",fontsize=18,color=dark,weight="bold")
fig.text(.025,.861,"纵轴为开发集 NRMSE，越低越好。不同面板独立缩放。横轴为累积训练行数，未计共享的 416 行开发集。",color=muted)
for j,(arm,color) in enumerate(colors.items()):
    x=.435+.136*j
    fig.add_artist(plt.Line2D([x],[.93],marker=markers[arm],ms=6,color=color,ls="none",transform=fig.transFigure))
    fig.text(x+.012,.93,f"{arm}   {labels[arm]}",fontsize=9.5,color=color,va="center")
for ax,seed in zip(axs.flat,[None,157,887,2357,6101,12203]):
    q=data if seed is None else data[data.seed==seed]
    for arm,color in colors.items():
        v=q[q.arm==arm].groupby("budget")["combined_normalized_rmse"].mean()
        ax.plot(v.index,v.values,lw=1.85,color=color,marker=markers[arm],ms=5,mec="white",mew=.55)
    ax.set_title("五组等权均值" if seed is None else f"seed {seed}",loc="left",fontsize=12,color=dark,pad=6,weight="bold")
    ax.set_xticks([333,365,397,429])
    ax.tick_params(axis="both",length=0,pad=6,labelcolor=muted)
    ax.yaxis.grid(color="#e4eaed",lw=.8)
    ax.margins(y=.12,x=.065)
    for s in ax.spines.values():s.set_visible(False)
fig.text(.025,.015,"I、C 从核对照各自的 L365 接续。每一步 C 先在自己的 L/U 上计算当轮 I 的分子名额和槽序，再在每个槽内按 EA 核挑选。",color=muted,fontsize=9.7)
fig.savefig(HERE/"curves.png",dpi=150,bbox_inches="tight",pad_inches=.18)
