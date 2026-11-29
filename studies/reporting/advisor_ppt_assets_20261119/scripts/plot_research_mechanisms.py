"""Render the literature map and four proposal diagrams as PNG, SVG, and PDF."""
from pathlib import Path
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "plots"
RED = "#8C1D2B"
INK = "#202931"
GRAY = "#485664"
RULE = "#D6DFE5"
PINK = "#FAF0F0"
WHITE = "#FFFFFF"
WASH = "#F4F7F8"
TEAL = "#285E65"
PALE_TEAL = "#EDF5F5"


def configure_fonts():
    candidates = [
        os.environ.get("ADVISOR_CJK_FONT"),
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            font_manager.fontManager.addfont(candidate)
            family = font_manager.FontProperties(fname=candidate).get_name()
            break
    else:
        family = "Noto Sans CJK SC"
        font_manager.findfont(family, fallback_to_default=False)
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", family],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "advisor_20261119_mechanisms",
    })


def write(ax, x, y, value, size=18, color=INK, weight="normal", align="left"):
    ax.text(x, y, value, color=color, ha=align, va="center",
            fontsize=size, fontweight=weight, linespacing=1.42)


def rect(ax, x, y, w, h, fill=WHITE, edge=RULE, rounding=1.0):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.003,rounding_size={rounding}",
        color=fill, edgecolor=None, linewidth=0,
    ))
    if edge:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0.003,rounding_size={rounding}",
            facecolor="none", edgecolor=edge, linewidth=1.1,
        ))


def link(ax, start, end, color=RED, curve=0, scale=16):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", color=color, mutation_scale=scale,
        shrinkA=0, shrinkB=0, lw=1.65, connectionstyle=f"arc3,rad={curve}",
    ))


def poly_link(ax, points, color=RED):
    ax.plot(*zip(*points[:-1]), color=color, lw=1.65, solid_capstyle="round")
    link(ax, points[-2], points[-1], color)


def canvas(page, title, subtitle, proposed=False):
    fig = plt.figure(figsize=(16, 9), facecolor=WHITE)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.set_axis_off()
    write(ax, 5, 93, page, 15, RED, "bold")
    if proposed:
        rect(ax, 81.5, 90.7, 13.5, 5.0, PINK, None)
        write(ax, 88.25, 93.2, "Proposed  拟研究", 13, RED, "bold", "center")
    write(ax, 5, 85.5, title, 32, INK, "bold")
    write(ax, 5, 78.7, subtitle, 16, GRAY)
    ax.plot((5, 95), (74.4, 74.4), color=RULE, lw=1.0)
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=240)
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def literature_map():
    fig, ax = canvas("P20", "语言模型在哪一层影响实验决策？",
                     "三类文献机制及其与柱色谱预测学习的接口")
    for x, title in [(7.0, "研究任务与代表工作"), (35.2, "语言模型提供"), (54.0, "数值方法执行"), (75.8, "本地可研究的接口")]:
        write(ax, x, 70.4, title, 15, RED, "bold")
    rows = [
        ("可信语言知识与决策", "HILO / LLINBO / LGBO", "BO · 优化目标值",
         "先验、候选提议\n区域偏好", "GP 均值、采集准则\n后验约束", "接受、修正或撤回\n语言建议"),
        ("自适应采集策略", "LMABO", "BO · 优化目标值",
         "读取优化状态\n选择采集函数", "EI / UCB / TS\n按选定准则采集", "识别适合不同\n模型状态的策略"),
        ("概率表示与科学模型", "GOLLuM / BMD", "BO / 显式模型发现",
         "实验文本表示\n候选科学模型", "GP 边际似然\n模型证据、联合信息增益", "用数值证据更新\n语言表示或科学假设"),
    ]
    for y, row in zip((53, 36, 19), rows):
        title, papers, goal, llm, numerical, local = row
        rect(ax, 5, y, 90, 15.3, WASH, None)
        write(ax, 7, y+11.7, title, 18, INK, "bold")
        write(ax, 7, y+7.4, papers, 16, RED, "bold")
        write(ax, 7, y+3.3, goal, 12, GRAY)
        write(ax, 35.2, y+7.7, llm, 16)
        write(ax, 54, y+7.7, numerical, 16)
        write(ax, 75.8, y+7.7, local, 16)
    rect(ax, 5, 6.5, 90, 8.6, PINK, None)
    write(ax, 7, 10.8, "柱色谱 Row AL  用批量新标签重训 QGeoGNN，以整体预测 NRMSE 和 AULC 评价收益。", 17, RED, "bold")
    save(fig, "P20_literature_mechanism_map")


def routes_map():
    fig, ax = canvas("P26", "四条研究路线及各自的可证伪问题",
                     "A 提供近期验证入口，B 是潜在主线，C 和 D 依据结果扩展。", True)
    cards = [
        (5, 48, "A  数值辅助选样", "近期验证入口", "依据  Free 纠错保真、行为差异和强数值基线",
         "能否修正可测缺陷，同时保留科学对照？", "SelectLLM / ActivePrune / HILO / LLINBO"),
        (51, 48, "B  科学假设与数值反馈", "潜在研究主线", "依据  m117/m125 修订、71 状态体积对照差异",
         "可证伪假设能否提供额外预测学习价值？", "BMD / GOLLuM / HILO"),
        (5, 23, "C  动态策略及配额", "有条件扩展", "依据  同状态赢家变化、长轨迹阶段差异",
         "哪些在线状态能预测策略和配额的收益？", "LMABO / LGBO / Systematic Evaluation"),
        (51, 23, "D  代理模型可学习性", "并行基础", "依据  体积响应偏弱、Skip 对照、区间欠覆盖",
         "模型在什么条件下能吸收有效实验信息？", "EPIG / GOLLuM / ActiveFusion"),
    ]
    for x, y, title, timing, evidence, question, literature in cards:
        rect(ax, x, y, 44, 22.5, WASH)
        write(ax, x+2, y+18.3, title, 20, RED, "bold")
        write(ax, x+42, y+18.2, timing, 13, GRAY, "normal", "right")
        write(ax, x+2, y+12.5, evidence, 14, GRAY)
        write(ax, x+2, y+8.1, question, 17, INK, "bold")
        write(ax, x+2, y+3.8, literature, 12, GRAY)
    write(ax, 5, 17.4, "13 条阅读笔记对照", 14, RED, "bold")
    write(ax, 5, 13, "1 阶段收益 C  ·  2 决策权 A  ·  3 分位数 D  ·  4 可测缺陷 A  ·  5 双向耦合 B  ·  6 模型学习 D  ·  7 GP 残差 / CW D", 13.5)
    write(ax, 5, 8.7, "8 校验 A/B  ·  9 AWCD A/C  ·  10 动态配额 C  ·  11 策略 / 跨任务 C  ·  12 软约束 A/B  ·  13 动态优先级 A/C", 13.5)
    save(fig, "P26_research_routes_map")


def node(ax, x, y, w, h, title, body, fill=WHITE):
    rect(ax, x, y, w, h, fill)
    write(ax, x+1.35, y+h*0.72, title, 16, RED, "bold")
    write(ax, x+1.35, y+h*0.33, body, 13.5, INK)


def critic_loop():
    fig, ax = canvas("P27", "数值 Critic 如何帮助定向修订？",
                     "同一冻结状态下检验数值诊断的增量，保护首答中合法且可核验的对照。", True)
    write(ax, 5, 69.5, "提案与修订流程", 20, RED, "bold")
    write(ax, 59.5, 69.5, "四臂同状态对照", 20, RED, "bold")
    node(ax, 15, 54, 30, 11, "LLM Proposal", "完整 32 个实验与可见科学理由", PINK)
    node(ax, 5.0, 34.8, 23, 13, "确定性 Verifier", "ID、身份、证据、单因素\n去重与配额检查", WASH)
    node(ax, 32, 34.8, 23, 13, "Numerical Critic", "覆盖、近邻冗余和候选对照\n仅用合格的风险信号", WASH)
    node(ax, 15, 20.8, 30, 9.4, "局部修订", "保留合法对照，仅替换问题候选", PINK)
    node(ax, 15, 6.5, 30, 9.4, "冻结 → 揭示 → 重训", "记录决策后取得标签并评价", WHITE)
    for start, end in [
        ((24.3, 54), (16.5, 48.2)), ((35.5, 54), (43.5, 48.2)),
        ((16.5, 34.5), (24.3, 30.5)), ((43.5, 34.5), (35.5, 30.5)),
        ((30, 20.5), (30, 16.2)),
    ]:
        link(ax, start, end)
    comparisons = [
        ("原 Free", "保留原提案臂"),
        ("Critic + 定向修订", "加入明确的数值反馈"),
        ("Placebo 自检重答", "等推理预算，省略几何诊断"),
        ("raw Gradient-LCMD32", "同状态数值基线"),
    ]
    for position, (title, subtitle) in enumerate(comparisons):
        y = 56.5 - 10.3*position
        rect(ax, 59.5, y, 35.5, 8.5, WASH if position != 2 else PINK, None)
        write(ax, 61.0, y+5.65, title, 16, INK, "bold")
        write(ax, 61.0, y+2.5, subtitle, 12.5, GRAY)
    write(ax, 59.5, 20.1, "计划  5 seed × L525/L1005 × 4 臂 = 40 fits", 15, RED, "bold")
    write(ax, 59.5, 13.0, "主评  Critic 对 Free 和 Placebo 的 Row NRMSE 差\n匹配校验流程、修订次数和推理预算", 13.2)
    save(fig, "P27_critic_loop")


def hypothesis_loop():
    fig, ax = canvas("P28", "科学假设与数值证据的双向反馈",
                     "把条件、预测、反例和证据发生时间绑定到可修订的主张。", True)
    nodes = [
        (5.0, 56, 24, 13, "提出可证伪假设", "固定与变化条件、方向、幅度\n竞争解释、证据 ID 与版本"),
        (34.7, 56, 24, 13, "绑定已观察证据", "已观察 H 的身份、单位、时序\n冻结预测与已揭示响应"),
        (34.7, 36.8, 24, 13, "数值诊断", "检查趋势、差分残差、反例\n验证风险信号的资格"),
        (34.7, 17.6, 24, 13, "设计区分性实验", "区分解释并兼顾目标覆盖\n评价批内冗余"),
        (5.0, 17.6, 24, 13, "反馈并修订假设", "新标签与重训结果\n保留历史版本和证据关系"),
    ]
    for x, y, w, h, title, body in nodes:
        node(ax, x, y, w, h, title, body, WASH)
    for start, end in [
        ((29.5, 62.6), (34.4, 62.6)), ((46.7, 55.6), (46.7, 50.2)),
        ((46.7, 36.5), (46.7, 31.0)), ((34.4, 24.1), (29.5, 24.1)),
        ((16.9, 31.0), (16.9, 55.6)),
    ]:
        link(ax, start, end)
    write(ax, 17.8, 43.3, "更新", 13, RED)
    rect(ax, 63, 17.6, 32, 51.4, PALE_TEAL, None)
    write(ax, 65, 64.3, "已观察案例  m117 · r10", 19, TEAL, "bold")
    write(ax, 65, 58.9, "PE/EA  5:1 → 10:1，其他条件固定", 15, INK)
    write(ax, 65, 52.7, "选前 V1 预测", 14, GRAY)
    write(ax, 92.8, 52.7, "−3.239 mL", 22, TEAL, "bold", "right")
    write(ax, 65, 45.8, "选后 V1 观测", 14, GRAY)
    write(ax, 92.8, 45.8, "+2.492 mL", 22, RED, "bold", "right")
    ax.plot((65, 93), (40.6, 40.6), color=RULE, lw=1)
    write(ax, 65, 36.3, "待检验的竞争解释示例", 16, TEAL, "bold")
    write(ax, 65, 28.8, "局部非单调、区域性模型失配、\n观测噪声或遗漏变量", 15, INK)
    write(ax, 5, 9.8, "计划用共同冻结状态检验显式化学信息 × 历史观测反馈；比较真实 NRMSE，后续比较 AULC。", 15, RED, "bold")
    save(fig, "P28_hypothesis_feedback_loop")


def qualification_roadmap():
    fig, ax = canvas("P31", "先识别有效机制，再验证全程学习收益",
                     "预先冻结状态、预算、校验、初始化、指标和门槛。", True)
    stages = [
        ("0  可靠性基础", "身份、ID 与证据局部修复", "合法实验通过校验\n且证据保真", "优先历史审计"),
        ("1  决策层 Critic", "五 seed × 两状态 × 四臂", "真实 NRMSE 优于\nFree 和等预算 Placebo", "计划 40 fits"),
        ("2  科学知识增量", "五 seed × 2×2 信息消融", "显式化学包与观测反馈\n有可归因的预测收益", "计划 20 fits"),
        ("3  短程到长程", "有限短轨迹 → 独立多 seed", "预定短窗通过后\n核验 raw AULC 与成本", "视筛查结果推进"),
    ]
    for i, (title, test, gate, size) in enumerate(stages):
        x = 5 + 23.05*i
        rect(ax, x, 31, 20.9, 37.4, PINK if i in (1, 2) else WASH)
        write(ax, x+1.25, 63.4, title, 17, RED, "bold")
        write(ax, x+1.25, 56.4, test, 12.5)
        write(ax, x+1.25, 50.0, "推进条件", 12.5, GRAY)
        write(ax, x+1.25, 43.7, gate, 14.8, INK, "bold")
        write(ax, x+1.25, 35.35, size, 13.5, RED, "bold")
        if i < len(stages)-1:
            write(ax, x+21.98, 49.5, "›", 21, RED, "bold", "center")
    rect(ax, 5, 11.5, 90, 12.7, PALE_TEAL, None)
    write(ax, 7, 19.5, "并行 D  代理模型条件响应", 17, TEAL, "bold")
    write(ax, 7, 15.2, "先审计真实条件对照，再做授权后的固定标签配对；局部差分和整体 Row NRMSE 同时过门槛。", 14.5)
    save(fig, "P31_qualification_roadmap")


if __name__ == "__main__":
    configure_fonts()
    OUT.mkdir(parents=True, exist_ok=True)
    for render in (literature_map, routes_map, critic_loop, hypothesis_loop, qualification_roadmap):
        render()
