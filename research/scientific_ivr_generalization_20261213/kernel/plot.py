"""Show paired, development-only results at each independent branch."""
from pathlib import Path
import numpy as np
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
codes={"E":("#be5322","^"),"I":("#0b777b","s"),"C":("#5145a6","o")}
groups=[333,429,525]
contrasts=["E-N","I-N","C-N","C-I","E-C"]
fields=["combined_normalized_rmse","seen_nrmse","unseen_nrmse"]
names=["全部 416 行","L333 已见分子","L333 未见分子"]
data=pd.read_csv(HERE/"tables/paired.csv")
seeds=[157,887,2357,6101,12203]
fig,axs=plt.subplots(3,3,figsize=(12.8,8.8),sharex="col")
fig.subplots_adjust(left=.118,right=.975,wspace=.23,top=.82,bottom=.117,hspace=.24)
fig.text(.03,.932,"独立一步重训后的配对误差差值",fontsize=18,color=dark,weight="bold")
fig.text(.03,.887,"横轴为前一方法减后一方法的开发集 NRMSE，负值代表改善。空心点为五个 seed，实心标记为等权均值。",color=muted)
for a,field in enumerate(fields):
    for b,budget in enumerate(groups):
        ax=axs[b,a]
        q=data[(data.budget==budget)&(data.metric==field)]
        if b==0:
            ax.set_title(names[a],loc="left",fontsize=12.5,color=dark,pad=8,weight="bold")
        ax.axvline(0,color="#8d9eab",lw=.9,zorder=1)
        for k,key in enumerate(contrasts):
            vals=q[q.contrast==key].set_index("seed").loc[seeds,"delta"].to_numpy()
            color,mark=codes[key[0]]
            ax.plot([min(vals),max(vals)],[k,k],lw=1,color="#c5d0d4")
            for i,x in enumerate(vals):
                ax.scatter(x,k+(i-2)*.078,s=19,facecolors="white",edgecolors=color,linewidth=.8,zorder=3)
            ax.scatter(vals.mean(),k,s=46,marker=mark,color=color,edgecolors="white",linewidth=.4,zorder=4)
        ax.set_yticks(range(len(contrasts)),labels=[s.replace("-"," − ") for s in contrasts])
        ax.set_ylim(4.5,-.5)
        ax.tick_params(axis="both",length=0,pad=6,labelcolor=muted,labelsize=9.5)
        ax.xaxis.grid(color="#e6ecef",linewidth=.75)
        for side in ax.spines.values(): side.set_visible(False)
        if a==0:
            ax.set_ylabel(f"L{budget} → {budget+32}",labelpad=10,color=dark,fontsize=10.5)
fig.text(.03,.027,"I 为分子截距，E 为分子内 EA 核，C 沿 I 的槽位按 E 选条件，N 为 Current-U Gradient-IVR。各列横轴单独缩放，分层固定于初始 L333。",color=muted,fontsize=9.8)
fig.savefig(HERE/"paired.png",dpi=150,bbox_inches="tight",pad_inches=.18)
