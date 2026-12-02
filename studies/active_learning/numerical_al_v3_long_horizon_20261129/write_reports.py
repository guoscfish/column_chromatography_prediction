"""Write Chinese continuous V3 reports from exported, sealed summaries."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .summarize import BATCH, CONFIG, CONFIG_PATH, PHASE_WINDOWS, SCORE, START, comparisons

STUDY = Path(__file__).resolve().parent
METHODS = tuple(item["id"] for item in CONFIG["methods"])
NAMES = dict(zip(METHODS, (
    "Gradient-IVR32", "Hybrid K3", "Random32", "Fixed Chemical Coverage32", "Core-set32", "CW-LCMD32",
), strict=True))
SEEDS = CONFIG["seeds"]
L813 = CONFIG["phase_1"]["terminal_labels"]
L1005 = CONFIG["phase_2"]["terminal_labels"]
TOTAL = len(METHODS) * len(SEEDS)
ROUND_KEY = ["method", "seed", "active_labels"]


def read_csv(path):
    try:
        return pd.read_csv(path, float_precision="round_trip")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def require_round_keys(frame, expected_source, terminal=L1005):
    if frame.empty:
        return
    rows = frame[ROUND_KEY]
    if (rows.isna().any().any() or rows.duplicated().any()
            or not set(rows.method) <= set(METHODS) or not set(rows.seed) <= set(SEEDS)
            or not set(rows.active_labels) <= set(range(START, terminal + 1, BATCH))):
        raise RuntimeError(f"inconsistent {expected_source} round identities")


def load_performance(summary):
    sources = {summary / name for name in (
        "per_round.csv", "batches.csv", "stage_aulc.csv", "thresholds.csv", "paired_vs_hybrid.csv",
    )}
    sources.update(path for name in ("curves.png", "paired_differences.png", "phase_1_review.json")
                   if (path := summary / name).is_file())
    digests = {path: sha256_file(path) for path in sources}
    points, picks = (read_csv(summary / f"{name}.csv") for name in ("per_round", "batches"))
    require_round_keys(points, "per-round development")
    require_round_keys(picks, "sealed acquisition")
    if points.empty or not np.isfinite(points[SCORE]).all():
        raise RuntimeError("no finite per-round development data")
    first_fit = {setup["id"]: setup["start_labels"] for setup in CONFIG["methods"]}
    for (method, _), route in points.groupby(["method", "seed"], sort=False):
        budgets = sorted(route.active_labels.tolist())
        if budgets != list(range(START, budgets[-1] + 1, BATCH)):
            raise RuntimeError("gap in a continuous learning curve")
        expected = route.active_labels.gt(first_fit[method]).astype(int)
        if not route.new_main_fits.eq(expected).all():
            raise RuntimeError("fresh main fit counters do not match the admitted start")
    if not picks.empty:
        state_keys = set(points[ROUND_KEY].itertuples(index=False, name=None))
        if any(tuple(row) not in state_keys for row in picks[ROUND_KEY].itertuples(index=False, name=None)):
            raise RuntimeError("sealed selection has no reportable source state")
        if (picks.active_labels.ge(L1005).any()
                or not picks.new_auxiliary_fits.eq(2 * picks.method.eq("hybrid")).all()):
            raise RuntimeError("auxiliary counters or terminal acquisition differ from frozen contract")
    aulc, thresholds, paired = (pd.DataFrame(rows) for rows in comparisons(points))
    thresholds["first_observed_labels"] = thresholds.first_observed_labels.astype(float)
    for name, expected in (("stage_aulc", aulc), ("thresholds", thresholds), ("paired_vs_hybrid", paired)):
        supplied = read_csv(summary / f"{name}.csv")
        try:
            pd.testing.assert_frame_equal(expected.reset_index(drop=True), supplied.reset_index(drop=True),
                                          check_dtype=False, atol=1e-12, rtol=1e-12)
        except AssertionError as exc:
            raise RuntimeError(f"summary {name} differs from the actual curves") from exc
    review = summary / "phase_1_review.json"
    if review.is_file():
        receipt = json.loads(review.read_text())
        if (receipt["decision"] != "CONTINUE_TO_L1005" or receipt["test_truth_access_count"] != 0
                or receipt["frozen_config_sha256"] != sha256_file(CONFIG_PATH)
                or points.active_labels.eq(L813).sum() != TOTAL):
            raise RuntimeError("L813 review mismatched or unqualified")
    return points, picks, aulc, thresholds, paired, digests


def load_mechanisms(path, points, terminal=L1005):
    if path is None:
        return {}, {}
    manifest_path = path / "mechanism_receipt.json"
    receipt = json.loads(manifest_path.read_text())
    if (receipt["frozen_config_sha256"] != sha256_file(CONFIG_PATH) or receipt["fits"]
            or receipt["new_label_reveals"] or receipt["test_truth_access_count"]):
        raise RuntimeError("mechanism evidence is outside the fixed validation policy")
    tables, digests = {}, {manifest_path: sha256_file(manifest_path)}
    known = set(points[ROUND_KEY].itertuples(index=False, name=None))
    for name, expected_digest in receipt["artifacts_sha256"].items():
        artifact = path / name
        if not artifact.resolve().is_relative_to(path.resolve()) or sha256_file(artifact) != expected_digest:
            raise RuntimeError(f"mechanism artifact checksum mismatch: {name}")
        digests[artifact] = expected_digest
        if artifact.suffix != ".csv":
            continue
        frame = read_csv(artifact)
        if len(frame) != receipt["counts"][artifact.stem]:
            raise RuntimeError(f"mechanism receipt row count mismatch: {name}")
        if not frame.empty and not set(frame[ROUND_KEY].itertuples(index=False, name=None)) <= known:
            raise RuntimeError(f"mechanism measurements include absent performance states: {name}")
        tables[artifact.stem] = frame
    require_round_keys(tables["round_coverage"], "mechanism coverage", terminal)
    require_round_keys(tables["ensemble_quality"], "ensemble quality", terminal)
    return tables, digests


def bind_completion(path, points, picks):
    if path is None:
        return None
    receipt = json.loads(path.read_text())
    budget = receipt["target"]
    methods = (CONFIG["phase_2"]["resource_priority_methods"]
               if budget == L1005 and receipt["trajectories"] < TOTAL else METHODS)
    cohort = points[points.method.isin(methods)]
    terminal = cohort[cohort.active_labels.eq(budget)]
    digests = {f"{row.method}-{row.seed}": row.fit_receipt_sha256 for row in terminal.itertuples(index=False)}
    auxiliary = 0 if picks.empty else int(picks.loc[
        picks.method.isin(methods) & picks.active_labels.lt(budget), "new_auxiliary_fits"
    ].sum())
    confirmed = int(cohort.loc[cohort.active_labels.le(budget), "new_main_fits"].sum())
    if (budget not in (L813, L1005) or receipt["test_truth_access_count"] != 0
            or set(digests) != {f"{method}-{seed}" for method in methods for seed in SEEDS}
            or any(not isinstance(value, str) or len(value) != 64 for value in digests.values())
            or digests != receipt["terminal_fit_receipts_sha256"] or receipt["trajectories"] != len(digests)
            or (confirmed, auxiliary) != (receipt["main_fits"], receipt["auxiliary_fits"])):
        raise RuntimeError("completion marker does not match summary terminal states and fit accounting")
    return {"target": budget, "trajectories": len(digests), "main_fits": confirmed,
            "auxiliary_fits": auxiliary, "sha256": sha256_file(path)}


def directions(first, later):
    a, b = np.asarray(first, dtype=float), np.asarray(later, dtype=float)
    return {
        "paired_seeds": len(a), "mean_first_delta": float(a.mean()) if len(a) else None,
        "mean_later_delta": float(b.mean()) if len(b) else None,
        "first_slower_later_better": int(np.sum((a > 0) & (b < 0))),
        "first_better_later_slower": int(np.sum((a < 0) & (b > 0))),
        "contains_tie": int(np.sum((a == 0) | (b == 0))),
    }


def reversals(points, aulc, endpoint_pairs=((525, L813), (L813, L1005), (525, L1005))):
    result = []
    for first, second in combinations(METHODS, 2):
        for start, later in endpoint_pairs:
            for scope, evidence in (("checkpoint", points), ("stage_aulc", aulc)):
                if evidence.empty:
                    continue
                budget = "active_labels" if scope == "checkpoint" else "to_labels"
                values = SCORE if scope == "checkpoint" else "normalized_aulc"
                subset = evidence[evidence.method.isin((first, second)) & evidence[budget].isin((start, later))]
                if scope == "stage_aulc":
                    subset = subset[~subset.from_labels.eq(START) | subset.to_labels.eq(525)]
                curves = subset.pivot(index="seed", columns=["method", budget], values=values)
                required = [(method, end) for method in (first, second) for end in (start, later)]
                if not all(column in curves for column in required):
                    continue
                paired = curves[required].dropna()
                if len(paired):
                    result.append({"scope": scope, "method": first, "reference": second,
                                   "earlier_end_labels": start, "later_end_labels": later,
                                   **directions(paired[first, start] - paired[second, start],
                                                paired[first, later] - paired[second, later])})
    return pd.DataFrame(result)


def fmt(value, digits=4, signed=False):
    if value is None or pd.isna(value):
        return "—"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def markdown_table(headers, rows):
    cells = [headers, ["---"] * len(headers), *rows]
    return ["", *("| " + " | ".join(map(str, row)) + " |" for row in cells), ""]


def link(path, output, label):
    return f"[{label}]({Path(os.path.relpath(path, output)).as_posix()})"


def figures(summary, output):
    choices = (("curves.png", "真实逐轮学习曲线"), ("paired_differences.png", "逐 seed 配对差值图"))
    return " · ".join(link(summary / name, output, title) for name, title in choices if (summary / name).is_file())


def performance_report(points, picks, aulc, thresholds, paired, switches, summary, output):
    at_813, at_1005 = (int(points.active_labels.eq(budget).sum()) for budget in (L813, L1005))
    planned_main = CONFIG["phase_1"]["new_main_fit_limit"] + CONFIG["phase_2"]["new_main_fit_limit"]
    planned_aux = CONFIG["phase_1"]["new_auxiliary_fit_limit"] + CONFIG["phase_2"]["new_auxiliary_fit_limit"]
    aux = 0 if picks.empty else int(picks.new_auxiliary_fits.sum())
    main = int(points.new_main_fits.sum())
    state = "全部轨迹达到 L1005" if (at_1005, main, aux) == (TOTAL, planned_main, planned_aux) else "有限进度快照"
    evidence_links = [figures(summary, output), link(summary / "per_round.csv", output, "逐轮 NRMSE、V1/V2 指标及 epoch"),
                      link(summary / "thresholds.csv", output, "逐种子首次过阈值"),
                      link(summary / "batches.csv", output, "批次与辅助拟合")]
    body = ["# 连续主动学习 V3 结果", "", f"**{state}。** 已封存 {main}/{planned_main} 次新增主拟合和 "
            f"{aux}/{planned_aux} 次新增辅助拟合，L813 为 {at_813}/{TOTAL} 条，L1005 为 {at_1005}/{TOTAL} 条。"
            "各数值均来自本次快照。25 条历史 A100 Stage A 轨迹各从自身 L429 接续，Fixed Chemical 的五条轨迹从共同 L333 起跑。"
            "V2 的 Random L813 重分叉结果属于另一个实验。", "",
            "合并 NRMSE 使用每个种子的冻结 L333 端点尺度。AULC 将窗内真实逐轮分数按梯形积分除以标签跨度。"
            "负配对差表示当前方法优于 Hybrid。缺少任一点的窗口不产生 AULC。", "",
            " · ".join(filter(None, evidence_links)), "", "## 实际进度"]
    progress = []
    for method in METHODS:
        frame = points[points.method.eq(method)]
        reached = frame.groupby("seed").active_labels.max()
        new_aux = 0 if picks.empty else int(picks.loc[picks.method.eq(method), "new_auxiliary_fits"].sum())
        seconds = frame.main_fit_seconds.dropna()
        diagnostic_seconds = frame.diagnostic_wall_seconds.dropna()
        progress.append([NAMES[method], f"{frame.active_labels.eq(L813).sum()}/{len(SEEDS)}",
                         f"{frame.active_labels.eq(L1005).sum()}/{len(SEEDS)}",
                         ", ".join(f"{seed}→{reached.get(seed, '—')}" for seed in SEEDS),
                         f"{frame.new_main_fits.sum()} / {new_aux}", fmt(seconds.sum() / 3600, 2),
                         fmt(diagnostic_seconds.sum() / 3600, 2)])
    body.extend(markdown_table(["方法", "L813", "L1005", "各 seed 最后预算", "新增主 / 辅", "主拟合时长总和 (h)",
                                "拟合后保存诊断时长总和 (h)"], progress))
    body.extend(["时长按工件中的计时字段相加。共享 GPU 的占用计量和空闲等待见计算台账。", "", "## 完整窗和配对结果"])
    rows = []
    for start, end in PHASE_WINDOWS:
        for method in METHODS:
            block = aulc[(aulc.method == method) & (aulc.from_labels == start) & (aulc.to_labels == end)] if len(aulc) else aulc
            match = paired[(paired.method == method) & (paired.from_labels == start) & (paired.to_labels == end)] if len(paired) else paired
            rows.append([f"L{start}–{end}", NAMES[method], f"{len(block)}/{len(SEEDS)}",
                         fmt(block.normalized_aulc.mean()) if len(block) else "—",
                         fmt(block.final_nrmse.mean()) if len(block) else "—", len(match),
                         fmt(match.delta_aulc_vs_hybrid.mean(), signed=True) if len(match) else "—",
                         fmt(match.delta_final_nrmse_vs_hybrid.mean(), signed=True) if len(match) else "—",
                         f"{match.delta_aulc_vs_hybrid.lt(0).sum()}/{len(match)}" if len(match) else "—"])
    body.extend(markdown_table(["窗口", "方法", "完整 seed", "平均 AULC", "平均终点 NRMSE", "配对 seed",
                                "ΔAULC", "Δ终点", "AULC 优于 Hybrid"], rows))
    body.extend(["## 阈值与排序变化", "", "首次达到阈值使用实际预算点。仍未达到者保留其右截尾预算。"])
    threshold_rows = []
    for (method, threshold), group in thresholds.groupby(["method", "threshold_nrmse"], sort=False):
        crossed = group.first_observed_labels.dropna()
        censored = group[group.first_observed_labels.isna()].last_observed_labels
        followup = f"L{int(censored.min())}–L{int(censored.max())}" if len(censored) else "—"
        threshold_rows.append([NAMES[method], fmt(threshold, 2), f"{len(crossed)}/{len(group)}",
                               fmt(crossed.median(), 0), followup])
    body.extend(markdown_table(["方法", "NRMSE 阈值", "已达到", "已达到 seed 的预算中位数", "未达到 seed 的末次预算"], threshold_rows))
    if switches.empty:
        body.append("当前快照没有两个里程碑均可配对的比较，排序反转待真实后段数据。")
    else:
        highlights = switches[(switches.method.eq("hybrid") | switches.reference.eq("hybrid"))
                              & switches.earlier_end_labels.eq(525)]
        reversal_rows = [["终点" if row.scope == "checkpoint" else "分窗 AULC", NAMES[row.method],
                          NAMES[row.reference], f"L{row.earlier_end_labels} → L{row.later_end_labels}", row.paired_seeds,
                          fmt(row.mean_first_delta, signed=True), fmt(row.mean_later_delta, signed=True),
                          row.first_slower_later_better, row.first_better_later_slower]
                         for row in highlights.itertuples(index=False)]
        body.extend(markdown_table(["比较", "方法", "参照", "阶段", "配对 seed", "早段 Δ", "晚段 Δ", "落后→占优", "占优→落后"], reversal_rows))
        body.append("反转按同一 seed 的差值严格变号计数，零差另外列出。各方法的完整配对见 [跨阶段反转 CSV](longitudinal_reversals.csv)。")
    return "\n".join(body).rstrip() + "\n"


def fixed_context(output):
    directory = STUDY / "chemical_diagnostics"
    path, manifest = directory / "L333_batches.csv", directory / "receipt.json"
    title = link(STUDY / "FIXED_CHEMICAL_DIAGNOSTICS.md", output, "L333 同状态对照")
    if not path.is_file():
        return f"首批化学覆盖与 PureLLM 的对照见 {title}。", {}
    record = json.loads(manifest.read_text())
    digest = sha256_file(path)
    if record["output_sha256"][path.name] != digest:
        raise RuntimeError("L333 chemical mechanism artifact differs from its receipt")
    scores = read_csv(path)
    data = scores[scores.method.isin({"fixed_chemical_coverage32", "purellm"})]
    if data.groupby("method").seed.apply(set).to_dict() != {"fixed_chemical_coverage32": set(SEEDS), "purellm": set(SEEDS)}:
        raise RuntimeError("initial chemical control has no complete paired seed coverage")
    mean = data.groupby("method")[["new_molecules", "chemical_mean_radius_reduction_fraction",
                                    "overlap_with_purellm"]].mean()
    fixed, pure = mean.loc["fixed_chemical_coverage32"], mean.loc["purellm"]
    return (f"在共享 L333 的五个种子中，Fixed Chemical 平均覆盖 {fixed.new_molecules:.1f} 个新分子，"
            f"已封存 PureLLM 首批为 {pure.new_molecules:.1f}。共享化学几何的平均半径降幅分别为 "
            f"{fixed.chemical_mean_radius_reduction_fraction:.2%} 与 {pure.chemical_mean_radius_reduction_fraction:.2%}，"
            f"批次平均重合 {fixed.overlap_with_purellm:.1f}/32 行。该分析是在相同 L/U 上得到的几何比较。"
            f"PureLLM 首批的效果归因和跨平台训练比较需要独立的匹配证据。{title}",
            {path: digest, manifest: sha256_file(manifest)})


def novelty_rows(coverage, pairs, windows=PHASE_WINDOWS[:3]):
    if "new_molecules" not in coverage:
        return []
    rows = []
    for start, end in windows:
        window = coverage[coverage.active_labels.ge(start) & coverage.active_labels.lt(end)].dropna(subset=["new_molecules"])
        for method, block in window.groupby("method", sort=False):
            means = block.groupby("seed")[["new_molecules", "distinct_molecules", "chemical_mean_reduction_fraction",
                                           "latent_mean_reduction_fraction"]].mean().mean()
            strict = pairs[pairs.method.eq(method) & pairs.active_labels.ge(start) & pairs.active_labels.lt(end)]
            rows.append([f"L{start}–{end}", NAMES[method], block.seed.nunique(), len(block),
                         fmt(means["new_molecules"], 2), fmt(means["distinct_molecules"], 2),
                         fmt(means["chemical_mean_reduction_fraction"], 3), fmt(means["latent_mean_reduction_fraction"], 3),
                         int(strict.batch_to_L_pairs.sum()), int(strict.batch_internal_pairs.sum())])
    return rows


def response_rows(response, windows=((525, L813), (L813, L1005))):
    if response.empty:
        return []
    budgets = {budget for window in windows for budget in window}
    data = response[response.active_labels.isin(budgets) & response.axis.isin(("EA_fraction", "V/ul"))]
    result = []
    for (method, axis, endpoint), block in data.groupby(["method", "axis", "endpoint"], sort=False):
        for start, end in windows:
            near = block[block.active_labels.isin((start, end))]
            mae = near.pivot(index="seed", columns="active_labels", values="difference_mae_ml").reindex(columns=(start, end))
            direction = near.pivot(index="seed", columns="active_labels", values="sign_accuracy_0p1ml").reindex(columns=(start, end))
            paired_mae, paired_sign = (table.dropna() for table in (mae, direction))
            if len(paired_mae):
                result.append([NAMES[method], axis, endpoint, f"L{start}–{end}", len(paired_mae),
                               fmt(paired_mae[start].mean(), 3), fmt(paired_mae[end].mean(), 3),
                               int(paired_mae[end].lt(paired_mae[start]).sum()), len(paired_sign),
                               fmt((paired_sign[end] - paired_sign[start]).mean(), signed=True)])
    return result


def associations(coverage, points, late_window=(L813, L1005)):
    rows = []
    if "observed_development_nrmse_gain" not in coverage:
        return pd.DataFrame()
    scores = coverage.copy()
    if {"initial_risk", "final_risk"} <= set(scores):
        scores["risk_reduction_fraction"] = 1 - scores.final_risk / scores.initial_risk.where(scores.initial_risk > 0)
    def rank(x, y):
        if len(x) >= 3 and x.nunique() > 1 and y.nunique() > 1:
            return float(spearmanr(x, y).statistic)
        return None

    for (method, seed), block in scores.groupby(["method", "seed"], sort=False):
        for signal in ("risk_reduction_fraction", "selected_gradient_norm_mean", "mean_pairwise_absolute_cosine",
                       "new_molecules", "chemical_mean_reduction_fraction", "latent_mean_reduction_fraction"):
            outcome = "observed_development_nrmse_gain"
            if signal in block:
                pairs = block[[signal, outcome]].dropna()
                if len(pairs):
                    rows.append({"scope": "same_trajectory_next_fit", "method": method, "seed": seed, "signal": signal,
                                 "pairs": len(pairs), "spearman": rank(pairs[signal], pairs[outcome])})
    endpoints = points[points.active_labels.isin(late_window)].pivot(
        index=["method", "seed"], columns="active_labels", values=SCORE
    ).reindex(columns=late_window).dropna()
    endpoints["late_gain"] = endpoints[late_window[0]] - endpoints[late_window[1]]
    early = scores[scores.active_labels.lt(525)].groupby(["method", "seed"])[
        ["new_molecules", "chemical_mean_reduction_fraction", "latent_mean_reduction_fraction"]
    ].mean().join(endpoints[["late_gain"]], how="inner")
    for method, block in early.groupby(level="method", sort=False):
        for signal in ("new_molecules", "chemical_mean_reduction_fraction", "latent_mean_reduction_fraction"):
            pairs = block[[signal, "late_gain"]].dropna()
            if len(pairs):
                rows.append({"scope": "early_mean_vs_late_gain", "method": method, "seed": None, "signal": signal,
                             "pairs": len(pairs), "spearman": rank(pairs[signal], pairs.late_gain)})
    return pd.DataFrame(rows)


def mechanism_report(tables, points, mechanism_dir, output, *, late_window=None):
    baseline, inputs = fixed_context(output)
    body = ["# 连续轨迹机制分析", "", baseline, "",
            "访问范围为已封存的 V3 状态、只含可观测字段的选择几何和共同开发验证集。"
            "固定化学半径按各 seed 的 L333 尺度比较。生产 Fixed Chemical 选择仍以当前 L 为尺度。"
            "V2 的冻结 Random 状态提供历史参照。", ""]
    if not tables:
        body.append("当前快照未提供 V3 机制回执，后续覆盖、局部响应、集成信号和互补性均待核验。")
        return "\n".join(body) + "\n", pd.DataFrame(), inputs
    coverage, pairs, response, ensemble, overlap = (tables[key] for key in (
        "round_coverage", "strict_batch_pairs", "validation_local_response", "ensemble_quality", "support_overlap",
    ))
    links = [link(mechanism_dir / f"{key}.csv", output, title) for key, title in (
        ("round_coverage", "逐轮覆盖与批内冗余"), ("strict_batch_pairs", "严格条件对"),
        ("validation_local_response", "局部响应"), ("ensemble_quality", "Hybrid K3 质量"),
        ("support_overlap", "训练支持互补性"),
    )]
    chart = mechanism_dir / "selection_mechanisms.png"
    if chart.is_file():
        links.append(link(chart, output, "分阶段机制图"))
    body.extend([" · ".join(links), "", "## 新分子与批次结构", "",
                 "先在每个 seed 的已封存批内求平均，再按 seed 等权；严格条件对为相应已封存批的合计。"
                 "尚未封存的历史阶段选点不外推。"])
    stage_windows = PHASE_WINDOWS[:3] + [late_window] if late_window is not None else PHASE_WINDOWS[:3]
    geometry = novelty_rows(coverage, pairs, stage_windows)
    if geometry:
        body.extend(markdown_table(["窗口", "方法", "seed", "批数", "新分子", "不同分子", "化学半径降幅",
                                    "latent 半径降幅", "批与 L 严格对", "批内严格对"], geometry))
    else:
        body.extend(["", "当前尚无具有机制回执的封存 B32。", ""])
    body.extend(["## 上样体积与 EA 比例的开发响应", "",
                 "误差是严格单因素开发对的端点差分 MAE（mL）。方向正确率只计真实变化幅度至少 0.1 mL 的对。"
                 "表中比较使用同一 seed 的两次真实 checkpoint。"])
    observed = response_rows(response, stage_windows[1:])
    if observed:
        body.extend(markdown_table(["方法", "轴", "端点", "预算变化", "误差配对 seed", "起点差分 MAE", "终点差分 MAE",
                                    "MAE 改善 seed", "方向配对 seed", "Δ方向正确率"], observed))
    else:
        body.extend(["", "当前尚无跨预算的已核验局部响应配对。", ""])
    body.extend(["## 信号质量与互补性", ""])
    quality = []
    if not ensemble.empty:
        for (method, budget), block in ensemble.groupby(["method", "active_labels"], sort=False):
            means = [fmt(block[field].mean()) if field in block else "—" for field in (
                "effective_rank", "V1_variance_vs_dev_squared_error_spearman", "V2_variance_vs_dev_squared_error_spearman",
            )]
            quality.append([NAMES[method], f"L{budget}", len(block), *means])
    if quality:
        body.extend(markdown_table(["方法", "预算", "seed", "有效秩", "V1 方差与平方误差 ρ", "V2 方差与平方误差 ρ"], quality))
    else:
        body.extend(["当前没有本轮已核验的关键预算 K3 概率信号。", ""])
    if not overlap.empty:
        overlap_rows = []
        for (budget, method, reference), block in overlap.groupby(["active_labels", "method", "other"], sort=False):
            overlap_rows.append([f"L{budget}", NAMES[method], NAMES[reference], len(block), fmt(block.jaccard.mean()),
                                 fmt(block.left_only.mean(), 1), fmt(block.right_only.mean(), 1)])
        body.extend(markdown_table(["预算", "方法", "参照", "配对 seed", "新增训练行 Jaccard", "方法独有行", "参照独有行"], overlap_rows))
        body.extend(["这些差异描述两条路径的训练支持。互补性对联合训练的收益仍需另行验证。", ""])
    association = associations(coverage, points, late_window or (L813, L1005))
    if len(association) and association.spearman.notna().any():
        body.extend(["[早期几何与后期收益、批次信号与下一轮真实收益的相关](mechanism_associations.csv)包含可计算的 Spearman ρ。"
                     "跨 seed 早期与晚期关联以实际取得的已封存早期批为输入。每个方法最多五个 seed。"
                     "重复预算点关联是轨迹内观察，持续训练中的策略效能与因果机制应分别解读。", ""])
    else:
        body.extend(["当前可用的跨阶段和逐轮信号样本不足以计算秩相关。", ""])
    body.append("Gradient-IVR 的单位噪声风险是数学代理指标。概率资格沿用 V2 审计的失败结论，跨数据集可靠性需要独立确认。")
    return "\n".join(body).rstrip() + "\n", association, inputs


def decision_report(points, paired, summary, completion):
    end_counts = {int(budget): int(points.active_labels.eq(budget).sum()) for budget in (L813, L1005)}
    final = paired[(paired.from_labels == START) & (paired.to_labels == L1005)] if len(paired) else paired
    body = ["# 下一阶段判定", "",
            f"本快照到达 L813 的轨迹为 {end_counts[L813]}/{TOTAL} 条，到达 L1005 的轨迹为 {end_counts[L1005]}/{TOTAL} 条。"
            "L1485 需要新决定和明确计算授权。", ""]
    if (summary / "phase_1_review.json").is_file():
        body.append("L813 审查回执已绑定五 seed 六方法的终点和实际拟合次数。阶段排名只是观察，续跑资格以工程、科学协议和现有资源为准。")
    else:
        body.append("本快照缺少完整的 L813 审查回执。阶段晋级需要单独核验，不由这里的开发集排名决定。")
    if completion is not None:
        body.extend(["", f"L{completion['target']} 完成回执与 {completion['trajectories']} 条终点 checkpoint 哈希、"
                     f"{completion['main_fits']} 次主拟合与 {completion['auxiliary_fits']} 次辅助拟合一致。"])
    complete = []
    for method, group in final.groupby("method", sort=False) if len(final) else []:
        if len(group) == len(SEEDS) and set(group.seed) == set(SEEDS):
            complete.append({"method": method, "d_auc": float(group.delta_aulc_vs_hybrid.mean()),
                             "d_end": float(group.delta_final_nrmse_vs_hybrid.mean()),
                             "wins": int(group.delta_aulc_vs_hybrid.lt(0).sum())})
    if complete:
        candidates = sorted(complete, key=lambda item: (item["d_auc"], item["d_end"]))
        body.extend(["", "## L1485 研究候选", "",
                     "下表仅列具有五 seed 完整匹配窗的方法，按全窗 AULC 比较各开发轨迹。"])
        body.extend(markdown_table(["方法", "ΔAULC 对 Hybrid", "ΔL1005 对 Hybrid", "AULC 占优 seed"], [
            [NAMES[item["method"]], fmt(item["d_auc"], signed=True), fmt(item["d_end"], signed=True),
             f"{item['wins']}/{len(SEEDS)}"] for item in candidates]))
        promising = [NAMES[item["method"]] for item in candidates if item["d_auc"] < 0 and item["d_end"] < 0]
        if promising:
            body.append("同时呈现全窗和终点平均优势的续跑候选为 " + "、".join(promising) +
                        "。是否延续还需复核逐 seed 效应、局部响应、实际增量耗时与算力，Hybrid 可作匹配对照。")
        else:
            body.append("目前已配对方法均未同时呈现全窗和终点平均优势，需要用分窗表现和成本解释潜在的续跑价值。")
    else:
        body.extend(["", "当前没有可用于筛选 L1485 候选的五 seed 完整全窗配对。"])
    if end_counts[L1005] < TOTAL:
        body.extend(["", "第二批方法的排序仍依赖第一批共同预算的实测证据。必要时按冻结资源顺序先保全 Gradient-IVR、Hybrid、"
                     "Random 与 Fixed Chemical 的五 seed 完整轨迹。"])
    else:
        body.extend(["", "第二批优先核验首批最有依据的延迟收益和局部条件响应。以已冻结状态复用预测，先测观察性收益能否在匹配状态下重现，"
                     "再决定是否为集成规模、全池 Hybrid 或其他未在首批启动的方法追加训练。"])
    body.extend(["", "下一阶段的科学问题是化学覆盖与局部条件对能否分别解释轨迹中后段的真实收益，"
                 "以及它们加入匹配的固定表示与数值对照后，对 PureLLM 的独立增益还剩多少。开发集结果和同状态代理仅支撑相应证据范围。"])
    return "\n".join(body).rstrip() + "\n"


def write_reports(summary, output, mechanisms=None, completion_path=None):
    points, picks, aulc, thresholds, paired, inputs = load_performance(summary)
    tables, mechanism_inputs = load_mechanisms(mechanisms, points)
    completion = bind_completion(completion_path, points, picks)
    switches = reversals(points, aulc)
    narrative, association, fixed_inputs = mechanism_report(tables, points, mechanisms, output)
    texts = {
        "RESULTS.md": performance_report(points, picks, aulc, thresholds, paired, switches, summary, output),
        "MECHANISM_ANALYSIS.md": narrative,
        "NEXT_STAGE_DECISION.md": decision_report(points, paired, summary, completion),
    }
    sources = {**inputs, **mechanism_inputs, **fixed_inputs}
    if completion is not None:
        sources[completion_path] = completion["sha256"]
    if any(sha256_file(path) != digest for path, digest in sources.items()):
        raise RuntimeError("input changed during report replay; use a sealed summary snapshot")
    output.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        destination = output / name
        temporary = destination.with_suffix(".md.tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(destination)
    tables_out = {"longitudinal_reversals.csv": switches, "mechanism_associations.csv": association}
    for name, data in tables_out.items():
        data.to_csv(output / name, index=False)
    result = {
        "frozen_config_sha256": sha256_file(CONFIG_PATH), "writer_sha256": sha256_file(Path(__file__)),
        "input_sha256": {os.path.relpath(path, output): digest for path, digest in sorted(sources.items())},
        "report_sha256": {name: sha256_file(output / name) for name in (*texts, *tables_out)},
        "sealed_curve_rows": len(points), "sealed_acquisition_rows": len(picks),
        "L813_trajectories": int(points.active_labels.eq(L813).sum()),
        "L1005_trajectories": int(points.active_labels.eq(L1005).sum()),
        "main_fits": int(points.new_main_fits.sum()),
        "auxiliary_fits": int(picks.new_auxiliary_fits.sum()) if len(picks) else 0,
        "bound_completion": completion, "further_training_launched": False, "test_truth_access_count": 0,
    }
    atomic_json(output / "report_receipt.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True, help="Output of summarize.py.")
    parser.add_argument("--mechanisms", type=Path, help="Optional output of analyze_mechanisms.py.")
    parser.add_argument("--completion", type=Path, help="Optional stage terminal-fit manifest such as phase_2_completed.json.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for generated Markdown, CSV and SHA-256 receipt.")
    args = parser.parse_args()
    result = write_reports(args.summary, args.output, args.mechanisms, args.completion)
    keys = ("L813_trajectories", "L1005_trajectories", "main_fits", "auxiliary_fits", "sealed_curve_rows")
    print(json.dumps({key: result[key] for key in keys}, sort_keys=True))


if __name__ == "__main__":
    main()
