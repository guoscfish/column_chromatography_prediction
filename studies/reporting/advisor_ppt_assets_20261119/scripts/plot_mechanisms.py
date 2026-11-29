#!/usr/bin/env python3
"""Build the P03, P07, P08, P10, P11 and P18 reporting figures.

From the repository root, run `python path/to/plot_mechanisms.py`. Use
`--use-bundled-data` to render from the two exported CSVs in a standalone
asset archive. Requires matplotlib with Arial Unicode MS or a compatible
Chinese font available. `ADVISOR_CJK_FONT` accepts an explicit font file.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle


OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent.parent.parent
SOURCES = OUT / "source_audit"
PLOTS = OUT / "plots"
STUDY = Path("studies/active_learning")
HISTORY = STUDY / "comprehensive_history_diagnostics_20261112"
RETRY = STUDY / "volume_response_retry_audit_20261117"
FREE_887 = STUDY / "free_cw_sol61_xhigh_five_to1485_20261101/selections/seed_887/free_cw_sol61_xhigh_rerun32"
F05 = Path("studies/reporting/advisor_ppt_20261118/sources/f05_prefix_batches.csv")

P03 = "P03_al_loop_editable"
P07 = "P07_m117_prediction_observation"
P08 = "P08_free_decision_failure"
P10 = "P10_representation_pipeline"
P11 = "P11_acquisition_comparison"
P18 = "P18_qgeognn_condition_path"
RED, INK, MUTED = "#9D1C35", "#23252B", "#505962"
BORDER, GRID, TINT, RED_TINT = "#D7DCE0", "#E3E6E9", "#F5F6F7", "#F8EAED"
TEAL, TAG = "#166466", "#F0F5F5"
WHITE = "#FFFFFF"


def configure_font():
    mac_font = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
    chosen = os.getenv("ADVISOR_CJK_FONT")
    if chosen or mac_font.is_file():
        font_path = chosen or str(mac_font)
        font_manager.fontManager.addfont(font_path)
        family = font_manager.FontProperties(fname=font_path).get_name()
    else:
        names = {font.name for font in font_manager.fontManager.ttflist}
        candidates = ("Noto Sans CJK SC", "Microsoft YaHei", "Arial Unicode MS", "WenQuanYi Zen Hei")
        family = next((name for name in candidates if name in names), None)
        if family is None:
            raise RuntimeError("Set ADVISOR_CJK_FONT to the path of an installed Chinese font")
    matplotlib.rcParams.update({
        "font.family": [family, "DejaVu Sans"], "svg.fonttype": "none",
        "pdf.fonttype": 42, "svg.hashsalt": "advisor20261119-mechanisms",
        "pdf.compression": 6,
    })


def read_csv(relative):
    with (ROOT / relative).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def digest(relative):
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def close(left, right):
    return math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-9)


def case_data():
    relative = HISTORY / "tables/reasoning_case_evidence.csv"
    case = [r for r in read_csv(relative)
            if r["seed"] == "887" and r["molecule_id"] == "m117" and r["round"] in {"10", "11"}]
    gain_path = HISTORY / "tables/batch_gains.csv"
    gains = [r for r in read_csv(gain_path) if r["seed"] == "887"
             and r["method"] == "new_free_cw_sol61_xhigh" and r["round"] in {"9", "10", "11"}]
    assert len(gains) == 3
    fields = ("pred_V1_ml", "pred_V2_ml", "true_V1_ml", "true_V2_ml")
    rows = []
    checkpoints = []
    for round_index, ratios in [(10, ("5/1", "10/1")), (11, ("20/1", "50/1"))]:
        folder = FREE_887 / f"round_{round_index:02}"
        freeze_path, selected_path, feedback_path = (folder / name for name in
                ("batch_freeze.json", "selection.json", "feedback.json"))
        freeze = read_json(freeze_path)
        selection = read_json(selected_path)
        feedback = read_json(feedback_path)
        assert freeze["seed"] == feedback["seed"] == 887
        assert freeze["round"] == feedback["round"] == round_index
        assert freeze["new_batch_labels_revealed"] is False
        assert digest(freeze_path) == feedback["batch_freeze_sha256"]
        assert digest(selected_path) == freeze["artifact_hashes"]["selection.json"]
        selected_ids = [row["id"] for row in selection["choices"]]
        assert freeze["batch_ids"] == selected_ids
        checkpoints.append(freeze["checkpoint_sha256"])
        for ratio in ratios:
            found = [row for row in case if row["round"] == str(round_index) and row["PE_EA"] == ratio]
            assert len(found) == 1
            audit = found[0]
            candidate_id = audit["id"]
            assert candidate_id in selected_ids
            assert (audit["density_g_ml"], audit["sample_ul"], audit["loading_solvent"],
                    int(float(audit["loading_solvent_ul"]))) == ("1.2143", "150.0", "DCM", 600)
            archived = [audit[key] for key in ("pred_V1_ml", "pred_V2_ml",
                                                "observed_after_selection_V1_ml",
                                                "observed_after_selection_V2_ml")]
            assert audit["source"] == str(feedback_path)
            old_prediction, = [row for row in freeze["premeasurement_predictions"] if row["candidate_id"] == candidate_id]
            revealed, = [row for row in feedback["records"] if row["candidate_id"] == candidate_id]
            assert all(close(old_prediction[key], value) for key, value in zip(fields[:2], archived[:2]))
            assert all(close(revealed[key], value) for key, value in zip(fields, archived))
            rows.append(dict(record_type="selected_case", seed=887, round=round_index, molecule_id="m117",
                             candidate_id=candidate_id, pe_ea=ratio.replace("/", ":"),
                             density_g_ml=audit["density_g_ml"], sample_volume_ul=audit["sample_ul"],
                             loading_solvent=audit["loading_solvent"], loading_volume_ul=audit["loading_solvent_ul"],
                             **dict(zip(fields, archived)), checkpoint_sha256=checkpoints[-1],
                             gain="", data_source=str(relative), freeze_source=str(freeze_path),
                             feedback_source=str(feedback_path), selection_source=str(selected_path),
                             display_role="plot point" if round_index == 10 else "continuation annotation only"))
    assert checkpoints[0] != checkpoints[1]
    deltas = {field: float(rows[1][field]) - float(rows[0][field]) for field in fields}
    rows.append({key: "" for key in rows[0]} | dict(record_type="r10_delta_10_to_5", seed=887, round=10,
               molecule_id="m117", **deltas, data_source=str(relative), display_role="delta = 10:1 minus 5:1"))
    for gain in gains:
        rows.append({key: "" for key in rows[0]} | dict(record_type="batch_validation_gain", seed=887,
                   round=gain["round"], gain=gain["gain"], data_source=str(gain_path),
                   display_role="validation gain = NRMSE before minus after"))
    return rows


def failure_data():
    behavior_path = HISTORY / "tables/behavior_batches.csv"
    batch_rows = read_csv(behavior_path)
    seeds = {157, 887, 2357, 6101, 12203}
    order = {"random32": "Random32", "gradient_lcmd32": "Raw Gradient-LCMD32",
             "numerical_hybrid32": "Numerical Hybrid32", "nocw": "NoCW Free32",
             "new_free_cw_sol61_xhigh": "New CW-Free32", "historical_free_mixed_model": "Historical Free32"}
    rows = []

    def add(metric, group, count, n, source, level, budget, note=""):
        rows.append(dict(metric=metric, group=group, count=count, denominator=n, percent=100*count/n,
                         level=level, budget=budget, source=str(source), note=note))

    for method, label in order.items():
        observations = [r for r in batch_rows if r["method"] == method and int(r["L_after"]) <= 1005]
        assert {int(r["seed"]) for r in observations} == seeds and len(observations) == 105
        n_slots = sum(int(r["condition_selected_slots"]) for r in observations)
        assert n_slots == 3360
        within = sum(int(r["within_any_single_selected_experiments"]) for r in observations)
        cross = sum(int(r["cross_any_single_selected_experiments"]) for r in observations)
        add("within_batch_single_factor", label, within, n_slots, behavior_path, "selected slots", "L333–1005",
            "Five seeds x 21 rounds x 32 slots per method; count each qualifying slot once")
        add("historical_single_factor", label, cross, n_slots, behavior_path, "selected slots", "L333–1005",
            "Same molecule, one factor differs against prior L; not the measure plotted")
    assert [(r["group"], r["count"]) for r in rows if r["metric"] == "within_batch_single_factor"] == [
        ("Random32", 186), ("Raw Gradient-LCMD32", 214), ("Numerical Hybrid32", 269),
        ("NoCW Free32", 673), ("New CW-Free32", 793), ("Historical Free32", 1335)]
    evidence_batch_path = HISTORY / "tables/reasoning_batches.csv"
    evidence_choice_path = HISTORY / "verification/reasoning_manual_review.json"
    evidence_batches = read_csv(evidence_batch_path)
    assert len(evidence_batches) == 180 and {int(r["seed"]) for r in evidence_batches} == seeds
    selected_count = sum(int(r["batch_size"]) for r in batch_rows if r["method"] == "new_free_cw_sol61_xhigh")
    assert selected_count == len(evidence_batches)*32 == 5760
    identity_errors = read_json(evidence_choice_path)["adjudication_counts"]["confirmed_selected_molecule_misattribution"]
    add("identity_misattribution_lower_bound", "New CW-Free32", identity_errors, selected_count,
        evidence_choice_path, "selected events", "L333–1485", "Manually adjudicated lower bound, not a total semantic error rate")
    hypotheses = sum(int(r["hypothesis_n"]) for r in evidence_batches)
    with_counterexamples = sum(int(r["contradiction_hypothesis_n"]) for r in evidence_batches)
    add("structured_counterexample", "New CW-Free32", with_counterexamples, hypotheses,
        evidence_batch_path, "hypotheses", "L333–1485")
    retries = read_csv(F05)
    prefixes = [r for r in retries if r["prefix_final"] == "True"]
    strict = [r for r in retries if r["accepted_exact_receipt"] == "True"]
    assert all(r["first_failure"] != "none" and r["accepted_exact_receipt"] == "True" for r in prefixes)
    original_ids = sum(int(r["original_legal"]) for r in prefixes)
    retained_ids = sum(int(r["historical_retained"]) for r in prefixes)
    assert (len(retries), len(prefixes), len(strict), original_ids, retained_ids) == (540, 127, 539, 3634, 440)
    add("prefix_after_failure", "all accepted Free32", len(prefixes), len(retries), F05,
        "accepted batches", "L333–1485", "540 includes the historical authorized manual ID transcription, nonprefix")
    add("prefix_after_failure_strict", "matched raw final responses", len(prefixes), len(strict), F05,
        "accepted batches", "L333–1485", "strict raw final-response cohort excludes that batch")
    add("retained_unique_legal_ids", "127 prefix batches", retained_ids, original_ids, F05,
        "initial unique legal ID events", "L333–1485", "All 127 followed failed validation and complete resubmission")
    return rows


class Figure:
    """A 160 × 90 layout using editable Matplotlib SVG text."""

    def __init__(self, title, subtitle=None):
        self.fig = plt.figure(figsize=(16, 9), facecolor=WHITE)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set(xlim=(0, 160), ylim=(90, 0))
        self.ax.axis("off")
        self.rect(5, 4.8, 0.64, 6.0, fill=RED, stroke="none", radius=0.2)
        self.text(7.2, 8.0, title, 30, weight="bold")
        if subtitle:
            self.text(7.2, 14.3, subtitle, 16, color=MUTED)

    def text(self, x, y, label, size=16, *, color=INK, align="left", weight="normal"):
        self.ax.text(x, y, label, fontsize=size, color=color, ha=align, va="center",
                     weight=weight, linespacing=1.33, zorder=8)

    def rect(self, x, y, w, h, *, fill=WHITE, stroke=BORDER, radius=1.3, width=1.1):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                        facecolor=fill, edgecolor=stroke, linewidth=width, zorder=1))

    def line(self, x1, y1, x2, y2, *, color=INK, width=1.4, style="-", zorder=4):
        self.ax.plot((x1, x2), (y1, y2), color=color, lw=width, ls=style,
                     solid_capstyle="round", zorder=zorder)

    def circle(self, x, y, radius=0.56, *, fill=INK, stroke="none", width=1.3, zorder=6):
        self.ax.add_patch(Circle((x, y), radius, facecolor=fill, edgecolor=stroke,
                                 linewidth=width, zorder=zorder))

    def ellipse(self, x, y, w, h, *, fill=TINT, stroke=BORDER, width=1.1, angle=0):
        self.ax.add_patch(Ellipse((x, y), w, h, angle=angle, facecolor=fill,
                                  edgecolor=stroke, lw=width, zorder=2))

    def arrow(self, start, end, *, color=INK, curve=0.0, dashed=False, width=1.7, scale=14):
        arrow = FancyArrowPatch(start, end, arrowstyle="-|>", color=color, linewidth=width,
                                connectionstyle=f"arc3,rad={curve}", mutation_scale=scale,
                                shrinkA=0, shrinkB=0, linestyle="--" if dashed else "-", zorder=5)
        self.ax.add_patch(arrow)

    def node(self, x, y, w, h, label, detail, *, active=False, label_size=20, detail_size=15):
        self.rect(x, y, w, h, fill=RED_TINT if active else TINT, stroke=RED if active else BORDER)
        self.text(x+w/2, y+h*.31, label, label_size, color=RED if active else INK, align="center", weight="bold")
        self.text(x+w/2, y+h*.69, detail, detail_size, color=MUTED, align="center")

    def footer(self, label):
        self.text(7.2, 84.8, label, 14, color=MUTED)

    def save(self, name):
        self.fig.savefig(PLOTS / f"{name}.png", dpi=240, facecolor=WHITE)
        self.fig.savefig(PLOTS / f"{name}.svg", facecolor=WHITE, metadata={"Date": None})
        self.fig.savefig(PLOTS / f"{name}.pdf", facecolor=WHITE, metadata={"CreationDate": None})
        plt.close(self.fig)


def draw_loop():
    f = Figure("4g 柱色谱预测的离线主动学习闭环", "L333 起步 · 每轮增加 32 个历史实测标签 · 各策略沿自身累积标签轨迹更新")
    f.node(7, 23, 42, 12.5, "H / L  已知历史", "初始 L333，累计已揭示标签", label_size=18, detail_size=14)
    f.node(7, 39, 42, 12.5, "U  尚未选择的候选", "分子、实验条件及当前预测", label_size=18, detail_size=14)
    f.node(59, 27.5, 42, 20, "采集下一批 B32", "策略确定 32 个合法 ID\n校验并冻结本批集合", active=True)
    f.node(111, 27.5, 42, 20, "揭示历史实测", "按冻结 ID 加入 V1 / V2\n获得 L + 32，更新 U", active=True)
    f.node(111, 58, 42, 16.5, "重训 QGeoGNN", "固定训练设置，从头重新拟合", label_size=18)
    f.node(59, 58, 42, 16.5, "验证集评价", "逐轮 combined NRMSE ↓", label_size=18)
    f.node(7, 58, 42, 16.5, "进入下一轮", "保存新模型、当前 L 与 U", label_size=18)
    for y in (29.3, 45.3):
        f.arrow((49, y), (58.7, (y + 37.5)/2))
    for start, end in [((101, 37.5),(110.7, 37.5)), ((132, 47.5),(132, 57.6)),
                       ((111, 66.25),(101.3, 66.25)), ((59, 66.25),(49.3, 66.25))]:
        f.arrow(start, end, color=RED)
    f.line(7, 66.25, 3.8, 66.25, color=RED, width=1.7)
    f.line(3.8, 66.25, 3.8, 29.3, color=RED, width=1.7)
    for y in (29.3, 45.25):
        f.arrow((3.8, y), (6.7, y), color=RED, scale=10)
    f.footer("NRMSE 衡量当前预测误差；AULC 为指定标签区间内原始逐轮 NRMSE 的归一化梯形面积。")
    f.save(P03)


def draw_case(rows):
    f = Figure("m117：选前预测与实测的变化方向相反", "seed 887 · r10 冻结同一模型 · 样品 150 μL、DCM 600 μL、密度 1.2143 g/mL 固定")
    plotted = [r for r in rows if r["display_role"] == "plot point"]
    followup = [r for r in rows if r["display_role"] == "continuation annotation only"]
    delta, = [r for r in rows if r["record_type"] == "r10_delta_10_to_5"]
    gains = [r for r in rows if r["record_type"] == "batch_validation_gain"]
    assert len(plotted) == len(followup) == 2
    f.line(106, 14.5, 110, 14.5, color=RED, width=2.2)
    f.circle(108, 14.5, fill=WHITE, stroke=RED)
    f.text(111, 14.5, "r10 选前 q50", 14, color=RED)
    f.line(132, 14.5, 136, 14.5, color=INK, width=2.2)
    f.circle(134, 14.5, fill=INK)
    f.text(137, 14.5, "r10 选后实测", 14)
    for left, endpoint in [(7, "V1"), (82, "V2")]:
        f.rect(left, 22, 71, 48, stroke=BORDER, radius=1.4)
        f.text(left+3, 26.5, f"{endpoint} 洗脱体积（mL）", 20, weight="bold")
        chart_left, chart_right, top, bottom = left+8, left+65, 31, 59
        scale_y = lambda value: bottom - value*(bottom-top)/50
        for value in range(0, 51, 10):
            y = scale_y(value)
            f.line(chart_left, y, chart_right, y, color=GRID, width=0.8)
            f.text(chart_left-1.5, y, str(value), 12, align="right", color=MUTED)
        x_values = [left+19, left+51]
        for entry, x in zip(plotted, x_values):
            f.text(x, 62.3, entry["pe_ea"], 13, align="center")
        for kind, color, empty, displacement in [("pred", RED, True, -2.8), ("true", INK, False, 2.8)]:
            metric = f"{kind}_{endpoint}_ml"
            values = [float(r[metric]) for r in plotted]
            y_values = [scale_y(value) for value in values]
            f.line(x_values[0], y_values[0], x_values[1], y_values[1], color=color, style="--" if empty else "-", width=2.2)
            for x, y, value in zip(x_values, y_values, values):
                f.circle(x, y, 0.68, fill=WHITE if empty else color, stroke=color, width=1.5)
                f.text(x, y+displacement, f"{value:.3f}", 14, color=color, align="center", weight="bold")
        f.text(left+35.5, 67.1,
               f"10:1 − 5:1   预测 {signed(delta[f'pred_{endpoint}_ml'], 3)}  /  实测 {signed(delta[f'true_{endpoint}_ml'], 3)} mL",
               14, color=MUTED, align="center")
    f.text(80, 73.1, "横轴：PE/EA 体积配比", 14, align="center", color=MUTED)
    f.rect(7, 76.9, 146, 7.2, fill=TINT, stroke="none")
    f.text(10, 80.6, "r11 继续选取 " + "、".join(r["pe_ea"] for r in followup), 16, color=RED, weight="bold")
    gain_string = "   ".join(f"r{r['round']} {signed(r['gain'], 4)}" for r in gains)
    f.text(149, 80.6, "整批验证误差下降量   " + gain_string, 14, color=MUTED, align="right")
    f.save(P07)


def signed(value, digits):
    return f"{float(value):+.{digits}f}".replace("-", "−")


def draw_failure(rows):
    f = Figure("Free LLM 的选择、证据与执行保真", "历史 4g Row 记录 · 各面板保留独立统计分母")
    f.rect(7, 21, 87, 59, stroke=BORDER)
    f.text(10, 26, "选择行为｜批内严格单因素对照", 21, weight="bold")
    f.text(10, 31, "L333–1005 · 每种策略 5 seeds × 21 批 × 32 名额", 14, color=MUTED)
    samples = [r for r in rows if r["metric"] == "within_batch_single_factor"]
    x0, x_end = 39, 83
    span = x_end - x0
    for tick in range(0, 41, 10):
        x = x0 + tick*span/40
        f.line(x, 36, x, 71.2, color=GRID, width=0.9, zorder=2)
        f.text(x, 74.0, f"{tick}%", 12, color=MUTED, align="center")
    for i, row in enumerate(samples):
        y = 39.2 + i*5.6
        value = float(row["percent"])
        label = row["group"]
        emphasized = label in {"New CW-Free32", "Random32"}
        color = RED if label == "New CW-Free32" else INK if emphasized else "#89949B"
        f.text(10, y, label, 14, color=color if emphasized else MUTED, weight="bold" if emphasized else "normal")
        f.ax.add_patch(Rectangle((x0,y-1.08), value*span/40, 2.16, color=color, lw=0, zorder=3))
        f.text(x0+value*span/40+1.05, y, f"{value:.2f}%", 13, color=color if emphasized else MUTED,
               weight="bold" if emphasized else "normal")
    f.text(10, 77.1, "同分子、仅一个记录条件不同；每个合格名额计一次。", 12.2, color=MUTED)
    lookup = {row["metric"]: row for row in rows}
    identity, hypothesis = (lookup[name] for name in ("identity_misattribution_lower_bound", "structured_counterexample"))
    prefix, kept = (lookup[name] for name in ("prefix_after_failure", "retained_unique_legal_ids"))
    for y, title in [(21, "科学证据｜身份与反例"), (51.5, "执行保真｜校验后的完整重答")]:
        f.rect(98, y, 55, 28.5, fill=RED_TINT if y > 30 else TINT, stroke="none")
        f.text(101, y+5, title, 18, color=RED if y > 30 else INK, weight="bold")
    f.text(101, 33, f"≥{identity['count']} / {int(identity['denominator']):,}", 24, color=RED, weight="bold")
    f.text(121, 33, "被确认写错分子归属的选择事件", 12.4, color=MUTED)
    f.text(101, 41.7, f"{hypothesis['count']} / {hypothesis['denominator']}", 23, color=RED, weight="bold")
    f.text(121, 41.7, "带结构化反例引用的假设", 12.4, color=MUTED)
    f.text(101, 63.5, f"{prefix['count']} / {prefix['denominator']}", 23, color=RED, weight="bold")
    f.text(121, 63.5, "重答后选中展示前 32 个的批次", 12.4, color=MUTED)
    f.text(101, 72.2, f"{kept['count']} / {int(kept['denominator']):,}", 23, color=RED, weight="bold")
    f.text(122, 72.2, f"127 批初案合法 ID 留存 {float(kept['percent']):.2f}%", 12.4, color=MUTED)
    f.footer("证据卡来自 New CW-Free32；执行卡合计三个 Free32 运行，540 批含 1 次历史授权人工 ID 订正。")
    f.save(P08)


def draw_representation():
    f = Figure("从预测输出到模型状态依赖的实验表示", "在当前冻结 QGeoGNN 上构造特征 · Raw 与 C/W 采用不同的输出坐标")
    shapes = [(7, 23, 24, "分子与条件", "分子图、洗脱剂\n上样与加载条件", False),
              (37, 23, 24, "冻结模型", "QGeoGNN\nV1 / V2 的 q50", False),
              (67, 23, 30, "全网参数梯度", "Raw：V1/s1，V2/s2\nCW：C/sC，W/sW", True),
              (103, 23, 22, "CountSketch", "两路雅可比拼接\n带符号哈希至 512 维", True),
              (131, 23, 22, "采集代理", "距离、核\n或概率代理的输入", False)]
    for x, y, w, label, detail, active in shapes:
        f.node(x, y, w, 23, label, detail, active=active, label_size=17, detail_size=13)
    for start, end in [(31,37),(61,67),(97,103),(125,131)]:
        f.arrow((start,34.5),(end-.3,34.5))
    f.rect(7, 51, 146, 29.5, fill=TINT, stroke="none")
    f.text(10, 56, "用两个 q50 端点得到洗脱位置和跨度", 18, weight="bold")
    x1, xc, x2 = 19, 47, 75
    f.line(x1, 65, x2, 65, color=INK, width=2.4)
    for x, label, color in [(x1, "V1", INK), (xc, "C", RED), (x2, "V2", INK)]:
        f.circle(x, 65, 0.72, fill=color)
        f.text(x, 62.2, label, 15, align="center", color=color)
    f.arrow((xc, 71), (x1, 71), color=RED, scale=12)
    f.arrow((xc, 71), (x2, 71), color=RED, scale=12)
    f.text(xc, 75.3, "W", size=15, color=RED, align="center")
    f.text(88, 63.5, "C = (V1 + V2) / 2", 22, weight="bold")
    f.text(122, 63.5, "W = V2 − V1", 22, weight="bold")
    f.text(88, 71.9, "s1 / s2：原端点固定尺度", 14, color=MUTED)
    f.text(122, 71.9, "sC / sW：L333 总体标准差", 14, color=MUTED)
    f.footer("源码对归一化预测输出求梯度。联合概率来自另行构造的代理，误差下降由重训后验证衡量。")
    f.save(P10)


def draw_acquisition():
    f = Figure("数值采集策略各自衡量什么", "二维机制示意 · 灰色为当前状态或参考，北大红为本步选择或信息路径")
    top_y, lower_y = 21, 53.5
    for x, y, w, label, sub in [
            (7,top_y,47,"LCMD","累计平方距离最大的簇 → 选簇内最远点"),
            (56.5,top_y,47,"MaxDet","当前 L 条件下的正则化 log-det 边际增量"),
            (106,top_y,47,"Kernel-IVR / GP-IVR","批内条件更新 → 降低参考集积分方差"),
            (7,lower_y,47,"BALD","观测与参数 / 潜在函数的互信息"),
            (56.5,lower_y,96.5,"EPIG","观测与目标位置未来观测的期望互信息")]:
        f.rect(x,y,w,28.6,fill=TINT,stroke="none")
        f.text(x+3,y+4.9,label,19,weight="bold")
        f.text(x+3,y+9.2,sub,12.5,color=MUTED)

    for cx, cy, w, h, fill, stroke in [(20,40,15,9,WHITE,BORDER),(39,40,20,11,RED_TINT,RED)]:
        f.ellipse(cx,cy,w,h,fill=fill,stroke=stroke)
    for x,y in [(16,39),(18,42),(22,41),(23,37.5),(34,39),(36,41),(39,44),(41.4,38)]:
        f.circle(x,y,.4,fill="#89949B")
    for x,y in [(20.5,40),(37.1,39.8)]:
        f.circle(x,y,.64,fill=INK)
    f.line(37.1,39.8,46.3,40.8,color=RED,style="--")
    f.circle(46.3,40.8,.7,fill=RED)

    ox, oy = 72.3,45
    f.arrow((ox,oy),(94,42),color=MUTED,width=1.7)
    f.arrow((ox,oy),(92.2,39.8),color="#B3BAC0",width=1.1,dashed=True)
    f.arrow((ox,oy),(80.6,34),color=RED,width=2.3)
    f.circle(ox,oy,.62,fill=INK)
    f.text(96,46.0,"已覆盖",11.3,color=MUTED,align="right")
    f.text(83,34.7,"互补方向",11.3,color=RED)

    f.text(110,37.8,"条件前",11.6,color=MUTED)
    f.text(110,44.2,"条件后",11.6,color=RED)
    for x, before, after in [(126,5.8,3.7),(133.5,7.8,3.9),(141,7.1,2.5),(148.6,5.0,3.0)]:
        for middle,height,color in [(37.8,before/2,MUTED),(44.2,after/2,RED)]:
            f.line(x,middle-height/2,x,middle+height/2,color=color,width=1.6)
            f.line(x-.65,middle-height/2,x+.65,middle-height/2,color=color,width=1.6)
            f.line(x-.65,middle+height/2,x+.65,middle+height/2,color=color,width=1.6)
            f.circle(x,middle,.32,fill=color)

    f.node(11,68.2,13,8.8,"Y(x)","候选观测",active=True,label_size=15,detail_size=10.5)
    f.node(35,68.2,15,8.8,"f(x)","潜在函数",label_size=14,detail_size=10.5)
    f.arrow((24.3,72.7),(34.5,72.7),color=RED)

    f.node(61,68.1,15,8.8,"Y(x)","候选观测",active=True,label_size=15,detail_size=10.5)
    for x,y in [(87.4,67.6),(90.3,72.4),(87.4,77.2)]:
        f.arrow((76.2,72.5),(x-.9,y),color=RED,width=1.1,scale=10)
        f.circle(x,y,.63,fill=RED)
    f.text(94,72.4,"目标分布 p* 上的 Y(x*)",13.4,color=MUTED)
    f.text(148,72.4,"E  [ I(Y(x); Y(x*) | D) ]",15.5,align="right",weight="bold")
    f.text(148,77.4,"对 x* ~ p* 取期望",11.1,align="right",color=MUTED)
    f.footer("历史 Kernel-IVR 使用梯度核；GP-IVR 使用 GP 后验。Numerical Hybrid 先按模型分歧筛选，再覆盖 latent 表示。")
    f.save(P11)


def draw_condition_path():
    f = Figure("QGeoGNN-V2 的条件补充与分位数输出", "依照当前源码 · 上样量经条件补充分支进入池化后的共同表示")
    f.node(7,22,32,19.5,"原子、键与键角图","键长、前四个洗脱剂描述符\n及分子图特征",label_size=17,detail_size=13)
    f.node(48,22,39,19.5,"Geometry Backbone","五层节点更新\nglobal sum pooling → 128 维",label_size=18,detail_size=13.4)
    f.node(7,52,32,22.5,"后期条件特征","上样量 = 密度 × 样品体积\n另外的连续量与加载溶剂",active=True,label_size=17,detail_size=13)
    f.node(48,52,39,22.5,"Condition Completion","4 个连续量 + 4 维加载溶剂嵌入\nLinear 8→16 → ReLU → Linear 16→128",active=True,label_size=17,detail_size=12.3)
    for y in (31.75,63.25):
        f.arrow((39.3,y),(47.7,y),color=RED if y>45 else INK)
        f.line(87,y,95.8,y,color=RED if y>45 else INK,width=1.7)
    f.arrow((95.8,31.75),(95.8,44.2),color=INK)
    f.arrow((95.8,63.25),(95.8,50.7),color=RED)
    f.circle(95.8,47.5,3.05,fill=WHITE,stroke=RED,width=1.7)
    f.text(95.8,47.5,"+",24,align="center",color=RED,weight="bold")
    f.text(98.2,60.8,"逐元素相加",12,color=RED)
    f.node(105,37,22,21,"共用预测头","Linear 128→6\nReLU",label_size=16,detail_size=13.5)
    f.arrow((98.95,47.5),(104.7,47.5),color=RED)
    for top, endpoint in [(27.5,"V1"),(52.5,"V2")]:
        f.node(133,top,20,15,endpoint,"q10 / q50 / q90",label_size=18,detail_size=12)
        f.arrow((127,47.5),(132.7,top+7.5),color=INK)
    f.text(7.2,79.0,"4 个连续量为洗脱剂氢键受体数和 logP、上样量、加载溶剂体积。上样量与加载溶剂体积按冻结尺度归一化。",13.2,color=MUTED)
    f.footer("原始样品体积通过密度乘积输入；推理截断为 [0, 10⁸]。两端点共享上游表示，六个分位数各占一行线性输出。")
    f.save(P18)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-bundled-data", action="store_true", help="Render without the research repository")
    args = parser.parse_args()
    configure_font()
    PLOTS.mkdir(exist_ok=True)
    SOURCES.mkdir(exist_ok=True)
    case_path = SOURCES / f"{P07}_plot_data.csv"
    failure_path = SOURCES / f"{P08}_plot_data.csv"
    if args.use_bundled_data:
        with case_path.open(encoding="utf-8", newline="") as stream:
            case = list(csv.DictReader(stream))
        with failure_path.open(encoding="utf-8", newline="") as stream:
            failures = list(csv.DictReader(stream))
    else:
        case, failures = case_data(), failure_data()
        write_rows(case_path, case)
        write_rows(failure_path, failures)
    draw_loop()
    draw_case(case)
    draw_failure(failures)
    draw_representation()
    draw_acquisition()
    draw_condition_path()


if __name__ == "__main__":
    main()
