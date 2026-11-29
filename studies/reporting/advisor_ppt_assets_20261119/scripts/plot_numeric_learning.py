#!/usr/bin/env python3
"""Render the P06, P12, and P13 figures from the portable plotted-value tables."""

import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator


OUT = Path(__file__).resolve().parents[1]
PLOTS = OUT / "plots"
DATA = OUT / "source_audit"
RED = "#8C1D2B"
INK = "#222328"
GRAY = "#50565E"
RULE = "#D6D8DB"
LIGHT = "#F2F2F3"
HISTORY = {
    "numerical_hybrid32": ("Numerical Hybrid32", "#8C1D2B", "solid"),
    "gradient_lcmd32": ("Raw Gradient-LCMD32", "#205B68", "solid"),
    "new_free_cw_sol61_xhigh": ("New CW-Free32", "#855D30", "dashdot"),
    "random32": ("Random32", "#535A63", "dashed"),
}
LONG_COMPARISON = {
    "cw_gradient_lcmd32": ("CW-LCMD32", "#205B68", "solid"),
    "historical_free_mixed_model": ("Historical CW-Free32", "#A05A16", "dashed"),
    "new_free_cw_sol61_xhigh": ("New CW-Free32", RED, "solid"),
    "nocw": ("NoCW-Free32", "#67528F", "dashdot"),
    "random32": ("Random32", "#454D55", (0, (6, 3))),
}
SEEDS = {157, 887, 2357, 6101, 12203}
GP = {
    "posterior_epig_conditional_greedy32": ("EPIG", RED, "solid"),
    "posterior_ivr_conditional_greedy32": ("GP-IVR", "#205B68", "dashed"),
}
STRATEGIES = {"gradient_lcmd": "LCMD", "kernel_ivr": "IVR", "gradient_maxdet": "MaxDet"}
FONT_CANDIDATES = ("/System/Library/Fonts/STHeiti Medium.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc")


def configure():
    for candidate in (os.environ.get("ADVISOR_CJK_FONT"), *FONT_CANDIDATES):
        if candidate and Path(candidate).is_file():
            font_manager.fontManager.addfont(candidate)
            cjk = font_manager.FontProperties(fname=candidate).get_name()
            break
    else:
        cjk = "Noto Sans CJK SC"
        font_manager.findfont(cjk, fallback_to_default=False)
    plt.rcParams.update({"font.family": ["DejaVu Sans", cjk], "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": RULE,
                         "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": GRAY, "font.size": 14,
                         "axes.unicode_minus": False, "svg.fonttype": "none", "svg.hashsalt": "advisor-numeric",
                         "pdf.fonttype": 42, "savefig.facecolor": "white"})


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def canvas(title, subtitle):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.add_artist(Line2D([.047, .095], [.948, .948], transform=fig.transFigure, color=RED, lw=4))
    fig.text(.047, .885, title, size=31, weight="bold")
    fig.text(.047, .831, subtitle, size=17, color=GRAY)
    return fig


def save(fig, stem):
    for extension in ("png", "svg", "pdf"):
        fig.savefig(PLOTS / f"{stem}.{extension}", dpi=250)
    plt.close(fig)


def draw_long_comparison():
    stem = "P06_combined_learning_curves"
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in read_csv(PLOTS / f"{stem}_plot_data.csv"):
        values = grouped[row["method"]][int(row["budget"])]
        seed = int(row["seed"])
        assert seed not in values, row
        values[seed] = float(row["nrmse"])
    assert grouped.keys() == LONG_COMPARISON.keys()

    fig = canvas("Free LLM、CW-LCMD 与随机采样的学习曲线",
                 "4g Row 验证集  |  每条线为五个 seed 的原始检查点均值，阴影为 ±1 个样本标准差")
    ax = fig.add_axes((.091, .192, .855, .535))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E5E7E9", linewidth=.85)
    ax.axvline(1005, color="#B7BCBF", linewidth=1.05, ls=(0, (3, 4)), zorder=1)
    handles = []
    for method, (label, color, style) in LONG_COMPARISON.items():
        curve = grouped[method]
        last = 1005 if method == "random32" else 1485
        budgets = sorted(curve)
        assert budgets == list(range(333, last + 1, 32)), method
        assert all(values.keys() == SEEDS for values in curve.values()), method
        averages = [mean(curve[budget].values()) for budget in budgets]
        spread = [stdev(curve[budget].values()) for budget in budgets]
        ax.fill_between(budgets, [m - s for m, s in zip(averages, spread)],
                        [m + s for m, s in zip(averages, spread)], color=color, alpha=.065, lw=0, zorder=2)
        line, = ax.plot(budgets, averages, color=color, ls=style, lw=2.65, label=label, zorder=3)
        handles.append(line)
        if method == "random32":
            ax.scatter(1005, averages[-1], s=34, color=color, edgecolor="white", lw=.75, zorder=4)
            ax.annotate("Random32 五 seed 截至 L1005", (1005, averages[-1]), xytext=(14, 11),
                        textcoords="offset points", size=14, color=color, va="bottom")

    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.514, .770), ncol=5,
               frameon=False, borderaxespad=0, handlelength=2.75, columnspacing=1.45, fontsize=14)
    ax.set_xlim(315, 1505)
    ax.set_ylim(.22, 1.055)
    ax.set_xticks([333, 525, 685, 845, 1005, 1165, 1325, 1485])
    ax.yaxis.set_major_locator(MultipleLocator(.10))
    ax.set_ylabel("Row 验证 NRMSE（越低越好）", size=15, labelpad=12)
    ax.set_xlabel("累计训练标签数 L（行）", size=15, labelpad=10)
    ax.tick_params(axis="both", length=0, pad=7, labelsize=14)
    fig.text(.091, .063, "五策略共同比较窗为 L333–L1005。四条长窗曲线继续显示至 L1485。",
             color=GRAY, size=14)
    save(fig, stem)


def curve_axes(fig, left, rows, methods):
    ax = fig.add_axes((left, .385, .386, .342))
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        grouped[row["method"]][int(row["seed"])][int(row["budget"])] = float(row["nrmse"])
    budgets = list(range(333, 1006, 32))
    for method, (_, color, dash) in reversed(list(methods.items())):
        seed_curves = list(grouped[method].values())
        for curve in seed_curves:
            ax.plot(budgets, [curve[budget] for budget in budgets], color=color, lw=.82, alpha=.24,
                    ls=dash, zorder=2)
    for method, (_, color, dash) in reversed(list(methods.items())):
        seed_curves = list(grouped[method].values())
        means = [mean(curve[budget] for curve in seed_curves) for budget in budgets]
        ax.plot(budgets, means, color="white", lw=4.8, alpha=.68, zorder=3)
        ax.plot(budgets, means, color=color, lw=2.5, ls=dash, zorder=4)
        ax.scatter([budgets[-1]], [means[-1]], s=20, color=color, linewidth=.7, edgecolor="white", zorder=5)
    ax.set_xlim(320, 1020)
    values = [float(row["nrmse"]) for row in rows]
    ax.set_ylim(min(.22, min(values) - .02), max(1.06, max(values) + .02))
    ax.yaxis.set_major_locator(MultipleLocator(.20))
    ax.set_xticks([333, 525, 685, 845, 1005])
    ax.set_ylabel("Row 验证 NRMSE", size=14, labelpad=10)
    ax.set_xlabel("训练标签数  L", size=14, labelpad=8)
    ax.grid(axis="y", color="#E4E5E7", linewidth=.75, zorder=0)
    ax.tick_params(axis="both", length=0, pad=5, labelsize=13)


def metric_table(fig, left, top, methods, scores):
    width = .413
    fig.add_artist(Rectangle((left, top - .034), width, .039, transform=fig.transFigure,
                             facecolor=LIGHT, edgecolor="none"))
    cols = (left + .025, left + .298, left + .397)
    for label, x, align in zip(("策略", "AULC", "L1005 NRMSE"), cols, ("left", "right", "right")):
        fig.text(x, top - .014, label, ha=align, va="center", size=13.5, weight="bold")
    for index, (method, (label, color, dash)) in enumerate(methods.items()):
        y = top - .055 - .040 * index
        fig.add_artist(Line2D([left + .025, left + .050], [y, y], transform=fig.transFigure, color=color,
                              ls=dash, lw=2.7))
        fig.text(left + .060, y, label, va="center", size=14, color=INK)
        rows = [r for r in scores if r["method"] == method]
        for metric, x in zip(("aulc", "endpoint"), cols[1:]):
            fig.text(x, y, f"{mean(float(r[metric]) for r in rows):.5f}", ha="right", va="center", size=14)
        line_y = y - .020
        fig.add_artist(Line2D([left, left + width], [line_y, line_y], transform=fig.transFigure,
                              color=RULE, lw=.6))


def draw_curves():
    stem = "P12_combined_numeric_panels"
    rows = read_csv(PLOTS / f"{stem}_plot_data.csv")
    scores = read_csv(DATA / "numeric_learning_seed_metrics.csv")
    diffs = read_csv(DATA / "numeric_GP_paired_differences.csv")
    fig = canvas("两项研究中的数值采集策略学习曲线", "L333–L1005  |  粗线为五个 seed 的等权均值，细线为各 seed 的原始检查点")
    fig.add_artist(Line2D([.500, .500], [.083, .794], transform=fig.transFigure, color=RULE, lw=1))
    fig.text(.051, .773, "历史 Row 主动学习基线", size=20, weight="bold")
    fig.text(.535, .773, "同一 GP 规则下的配对开发实验", size=20, weight="bold")
    for panel, pos, methods in (("historical_validation", .081, HISTORY), ("gp_development_validation", .565, GP)):
        curve_axes(fig, pos, [r for r in rows if r["panel"] == panel], methods)
    metric_table(fig, .047, .283, HISTORY, [r for r in scores if r["window"] == "short_five_seed"])
    metric_table(fig, .536, .283, GP, [r for r in scores if r["window"] == "gp_development_validation"])
    fig.text(.536, .126, f"EPIG − GP-IVR   ΔAULC {mean(float(r['aulc']) for r in diffs):+.5f}",
             size=15, color=RED, weight="bold")
    fig.text(.536, .085, "AULC  5/5 较低    终点  2/5 较低    完成  210/210 次后续拟合", size=13.5, color=INK)
    fig.text(.047, .030, "AULC 为原始曲线梯形积分除以预算跨度；两面板各按原研究协议呈现。原 GP 概率资格门槛尚未全部通过。",
             color=GRAY, size=12.5)
    save(fig, stem)


def draw_branch_matrix():
    stem = "P13_same_state_winner_heatmap"
    rows = read_csv(PLOTS / f"{stem}_plot_data.csv")
    groups = defaultdict(dict)
    for row in rows:
        groups[(row["seed"], row["anchor_budget"], row["source_trajectory"], row["source_round"])][row["strategy"]] = row
    fig = canvas("八个冻结锚点的策略赢家随状态改变", "两种来源轨迹 × 两个起点预算 × 两个 seed  |  冻结后已发布的测试汇总，数值越低越好")
    ax = fig.add_axes((.045, .175, .916, .590))
    ax.set_xlim(0, 15.50)
    ax.set_ylim(9.26, -.66)
    ax.axis("off")
    heading_centers = (5.10, 8.54, 11.98)
    metric_columns = (("第一批 NRMSE  +32", "NRMSE_plus32", "winner_plus32"),
                      ("第二批 NRMSE  +64", "NRMSE_plus64", "winner_plus64"),
                      ("两批 short-AULC", "short_AULC", "winner_short_AULC"))
    for x, (label, _, _) in zip(heading_centers, metric_columns):
        ax.text(x, -.40, label, size=17, ha="center", va="center", weight="bold")
        ax.plot([x - 1.52, x + 1.52], [-.03, -.03], color=RULE, lw=1)
        for index, label in enumerate(STRATEGIES.values()):
            ax.text(x + (index - 1) * 1.00, .41, label, size=13.5, ha="center", va="center", color=GRAY)
    for x, label in ((.03, "Seed"), (.91, "预算"), (1.74, "来源轨迹"), (14.59, "赢家变化")):
        ax.text(x, .42, label, size=15, ha="left" if x < 14 else "center", va="center", weight="bold")
    for index, ((seed, budget, source, source_round), strategies) in enumerate(groups.items()):
        y = 1.12 + .95 * index + .17 * (index >= 4)
        if index == 4:
            ax.plot([0, 15.42], [y - .56, y - .56], lw=1.1, color=RULE)
        ax.text(.03, y, seed, size=15.5, va="center", weight="bold")
        ax.text(.91, y, f"L{budget}", size=15.5, va="center")
        ax.text(1.74, y, f"{STRATEGIES[source]} · r{source_round}", size=15.5, va="center")
        for x, (_, metric, winner_key) in zip(heading_centers, metric_columns):
            for offset, (strategy, row) in enumerate(strategies.items(), start=-1):
                winner = row[winner_key] == strategy
                mid = x + offset
                ax.add_patch(Rectangle((mid - .487, y - .387), .974, .774,
                                       facecolor=RED if winner else LIGHT, edgecolor="none"))
                ax.text(mid, y, f"{float(row[metric]):.4f}", color="white" if winner else INK, size=13.0,
                        ha="center", va="center", weight="bold" if winner else "regular")
        row = next(iter(strategies.values()))
        changed = row["first_second_winner_changed"] == "True"
        ax.text(14.59, y, "改变" if changed else "相同", size=15, ha="center", va="center",
                color=RED if changed else GRAY, weight="bold" if changed else "regular")
    fig.text(.047, .114, "五个锚点的 +32 和 +64 赢家不同（5/8）", size=17.5, weight="bold", color=RED)
    fig.text(.554, .114, "short-AULC 赢家    LCMD 4  ·  IVR 4  ·  MaxDet 0", size=16.5, weight="bold")
    fig.text(.047, .053, "深红为每个锚点在对应指标下的最小值。short-AULC 对起点、+32、+64 的 NRMSE 做归一化梯形积分。",
             size=12.8, color=GRAY)
    save(fig, stem)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    pages = {"P06": draw_long_comparison, "P12": draw_curves, "P13": draw_branch_matrix}
    parser.add_argument("--page", choices=pages)
    args = parser.parse_args()
    configure()
    for draw in (pages[args.page],) if args.page else pages.values():
        draw()
