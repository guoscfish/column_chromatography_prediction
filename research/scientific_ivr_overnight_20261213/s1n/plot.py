"""Draw all paired curves with common axes. No smoothing."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
from analysis import GRID, METRIC, HERE, TABLES

COLORS={'S1N':'#783EA2','S3N':'#B63C26','S6N':'#086F67','N':'#344C88','S':'#B57818'}
NAMES={'S1N':'L365 切换','S3N':'L429 切换','S6N':'L525 切换','N':'Current-U IVR','S':'Scientific P0'}
MARKERS={'S1N':'v','S3N':'o','S6N':'s','N':'^','S':'D'}


def plot():
    data=pd.read_csv(TABLES/'curves.csv')
    values=pd.read_csv(TABLES/'switch_paired.csv').query("metric=='aulc' and left=='S1N' and right=='S3N'")
    assert len(data)==275 and len(values)==5
    mpl.rcParams.update({'axes.unicode_minus':False, 'font.family':next(f for f in ['PingFang SC','PingFang HK','Noto Sans CJK SC','Microsoft YaHei','Arial Unicode MS','SimHei'] if f in {ff.name for ff in font_manager.fontManager.ttflist}),'font.size':10,'text.color':'#17263A','axes.labelcolor':'#17263A',
                         'xtick.color':'#495A6B','ytick.color':'#495A6B','axes.titleweight':'bold','axes.titlelocation':'left'})
    fig,axes=plt.subplots(2,3,figsize=(14,8.1),sharex=True,sharey=True)
    fig.subplots_adjust(top=.80,bottom=.113,left=.07,right=.978,hspace=.33,wspace=.13)
    fig.text(.07,.948,'只用一轮 Scientific，能否保留全程收益？',fontsize=21,weight='bold')
    fig.text(.07,.905,'4 g 行划分　每轮 32 个标签　开发集 NRMSE 越低越好',color='#465568',size=12)
    for ax,seed in zip(axes.flat,[0,157,887,2357,6101,12203]):
        subset=data if not seed else data[data.seed==seed]
        diff=values.delta.mean() if not seed else values[values.seed==seed].delta.item()
        ax.set_title('五个 seed 均值' if not seed else f'Seed {seed}',fontsize=13,pad=10)
        ax.text(.99,1.045,f'Δ {diff:+.4f}',transform=ax.transAxes,ha='right',color='#495A6B')
        for t in (365,429,525):
            ax.axvline(t,color='#A6B0BE',lw=1,ls='--',zorder=0)
        for arm in ('S1N','S3N','S6N','N','S'):
            pts=subset[subset.strategy==arm].groupby('budget')[METRIC].mean()
            # Draw the shared prefix once. All branches inherit all Scientific points to the fork.
            pts=pts.loc[{'S1N':365,'S3N':429,'S6N':525}.get(arm,333):]
            ax.plot(pts.index,pts,color=COLORS[arm],label=NAMES[arm],lw=2 if seed else 2.6,
                    marker=MARKERS[arm],ms=4.5 if seed else 5.3,markeredgewidth=.45,markeredgecolor='white')
        ax.spines[:].set_visible(False)
        ax.set_xticks([333,365,429,493,525,589,653])
        ax.set_xlim(325,661)
        ax.tick_params(length=0,pad=5,labelbottom=True)
        ax.grid(axis='y',color='#DFE6EA',lw=.75)
        ax.set_axisbelow(True)
        if not seed:
            ax.set_facecolor('#F2F6F8')
    for ax in axes[:,0]:
        ax.set_ylabel('NRMSE')
    fig.legend(*axes[0,0].get_legend_handles_labels(),frameon=False,loc='upper right',bbox_to_anchor=(.984,.894),ncol=5)
    fig.text(.07,.048,'横轴为已标注行数，含初始 333 行。虚线为分叉点，切换前沿用 Scientific P0。Δ 为 L365 切换减 L429 切换的全程归一化 AULC。',size=10.5)
    fig.savefig(HERE/'curves.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    plot()
