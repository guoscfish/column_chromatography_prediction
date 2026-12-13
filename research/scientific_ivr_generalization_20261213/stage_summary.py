"""Fixed-state training repeats and hindsight headroom, displayed on separate scales."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
HERE=Path(__file__).resolve().parent
fonts={f.name for f in font_manager.fontManager.ttflist}
font=next(x for x in ['PingFang SC','PingFang HK','Noto Sans CJK SC','Microsoft YaHei','Arial Unicode MS'] if x in fonts)
plt.rcParams.update({'font.family':font,'font.size':10,'axes.unicode_minus':False})
ink='#172f42';dark='#0c7270';red='#ac5523';slate='#405e71';blue='#386198'
stages=[333,365,397,429,525]
seeds=[157,887,2357,6101,12203]
def read(name):
    with (HERE/(name+'.csv')).open() as f:return list(csv.DictReader(f))
rep={(int(x['seed']),int(x['start'])):x for x in read('replicated_states')}
y=np.arange(len(seeds))
fig,(left,right)=plt.subplots(1,2,figsize=(12.6,5.65),gridspec_kw={'width_ratios':[1.15,1]})
fig.subplots_adjust(left=.078,right=.97,bottom=.22,top=.73,wspace=.34)
fig.text(.015,.934,'第三批的赢家因划分而异，换训练随机数后仍保持一致',size=18,weight=500,color=ink)
fig.text(.016,.863,'4 g 行划分   /   各阶段从原 Scientific 状态独立出发   /   每批 32 行   /   每组 3 个训练成员',size=11,color=slate)
for ax in [left,right]:
    ax.set_ylim(4.55,-.55)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='both',length=0,pad=7,colors=slate)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e3e9ec',linewidth=.8)
    ax.set_yticks(y)
left.set_title('L397 → L429    IVR 减 Scientific 的 NRMSE',loc='left',pad=19,color=ink,fontsize=12)
left.set_xlim(-.157,.157)
left.set_xticks([-.15,-.1,-.05,0,.05,.10,.15])
left.set_yticklabels(seeds,color=ink)
left.axvline(0,color=slate,lw=.95)
for i,s in enumerate(seeds):
    r=rep[s,397]
    d=float(r['N_minus_S'])
    pts=np.array([float(r['member'+str(j)]) for j in range(3)])
    col=dark if d<0 else red
    left.hlines(i,min(pts),max(pts),color=col,lw=1.2)
    left.scatter(pts,np.array([-.13,0,.13])+i,s=40,facecolor='white',edgecolor=col,lw=1.3,zorder=3)
    left.scatter(d,i,s=42,c=col,marker='D',zorder=4)
    x=max(pts)+.009 if d<0 and s!=887 else min(pts)-.009
    left.text(x,i,f'{d:+.4f}',ha='left' if d<0 and s!=887 else 'right',va='center',color=ink,fontsize=10)
left.set_xlabel('负值有利于 IVR                         正值有利于 Scientific',color=slate,labelpad=8)
right.set_title('分阶段事后选择的最大改善量',loc='left',pad=19,color=ink,fontsize=12)
a,b=[{int(t['stage']):float(t['room_after_stage_best']) for t in read(f) if not t['omit'] and t['stage']!='equal'} for f in ['headroom','replicated_headroom']]
right.set_yticklabels(['L'+str(t) for t in stages],color=ink)
right.set_xlim(0,.051)
right.set_xticks([0,.01,.02,.03,.04,.05])
right.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.2f}'))
for i,t in enumerate(stages):
    right.barh(i-.15,a[t],height=.23,color='#becbd4')
    right.barh(i+.14,b[t],height=.23,color=blue)
    right.text(b[t]+.001,i+.14,f'{b[t]:.4f}',va='center',fontsize=10,color=ink)
right.set_xlabel('相对该阶段全组最佳固定方法的 NRMSE 降幅',color=slate,labelpad=8)
fig.text(.015,.045,'左图    空心圆为单个训练成员，菱形为三成员均值。',color=slate)
fig.text(.56,.045,'右图    灰色为原成员，蓝色为先平均三成员再比较。',color=slate)
fig.savefig(HERE/'stage-opportunity.png',dpi=190)
