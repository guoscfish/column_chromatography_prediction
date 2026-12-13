"""Draw paired contrasts once all five sealed fits are available."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm

HERE = Path(__file__).resolve().parent
COLS = [("DS_minus_S", "D(S) − S"), ("DSol_minus_Sol", "D(Sol) − Sol"),
        ("interaction", "修订差值之差"), ("DSol_minus_N", "D(Sol) − N"), ("DSol_minus_DS", "D(Sol) − D(S)")]


def main():
    with (HERE / "paired.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 5 or not all(r["status"] in {"fit","reuse"} for r in rows):
        raise SystemExit("five complete paired rows required")
    values = [[float(row[k]) for k, _ in COLS] for row in rows]
    values.append([mean(col) for col in zip(*values)])
    for path in ("/System/Library/Fonts/STHeiti Medium.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            family = font_manager.FontProperties(fname=path).get_name()
            break
    else:
        family = "Noto Sans CJK SC"
    fg, muted = "#132f3c", "#436271"
    plt.rcParams.update({"font.family":["DejaVu Sans",family],"text.color":fg,"xtick.color":fg,"ytick.color":fg})
    fig, ax = plt.subplots(figsize=(11,5.6), dpi=170)
    fig.subplots_adjust(left=.102,right=.98,bottom=.173,top=.706)
    fig.text(.033,.925,"修订后的误差变化与最终差距",weight="bold",size=18)
    fig.text(.033,.86,"L333 → L365    4 g 行划分     S 指 Astra/xhigh，Sol 指 Sol/max，N 指独立 Current-U IVR。",size=11,color=muted)
    colors = LinearSegmentedColormap.from_list("diff", ["#075e62","#b2e4db","#f2f6f8","#f4c399","#a04612"])
    scale = max(abs(v) for row in values for v in row)
    norm = SymLogNorm(linthresh=.005,vmin=-scale,vmax=scale)
    ax.imshow(values,cmap=colors,norm=norm,aspect="auto")
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(COLS)), [name for _, name in COLS],size=11,weight="bold")
    ax.set_yticks(range(6),[r["seed"] for r in rows]+["均值"],size=11)
    ax.tick_params(length=0,pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i,row in enumerate(values):
        for j,v in enumerate(row):
            ax.text(j,i,f"{v:+.5f}".replace("-","−"),ha="center",va="center",
                    color="white" if abs(norm(v)-.5)>.367 else fg,
                    weight="bold" if i==5 or j==2 else "normal",size=11.5)
    for i in range(5):
        ax.axhline(i+.5,lw=4 if i==4 else 1.6,color="white")
    for i in range(len(COLS)-1):
        ax.axvline(i+.5,lw=3.8 if i in (1,2) else 1.6,color="white")
    fig.text(.033,.093,"各格为开发集 NRMSE 差值。绿色为负，橙色为正。颜色深浅用对称对数尺度，数字为原值。",size=10,color=muted)
    fig.text(.033,.041,"中列 = [D(Sol) − Sol] − [D(S) − S]，负值表示 Sol 的修订收益更大。右侧两列比较修订后能否超过 N 和 D(S)。",size=10,color=muted)
    fig.savefig(HERE / "contrasts.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
