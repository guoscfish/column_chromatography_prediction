"""Verify and report the complete, user-authorized V3 L1485 experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from . import analyze_mechanisms, compute_snapshot, phase_integrity, summarize, write_reports
from .admission import read_json, require
from .extension_contract import EXTENSION_BOUNDARY, EXTENSION_ROUND, EXTENSION_TARGET
from .handoff import read_report_seal
from .run_v3 import FINAL_ROUNDS, METHODS, SEEDS, starting_round


START, BATCH, SCORE = summarize.START, summarize.BATCH, summarize.SCORE
LATE_WINDOW = (EXTENSION_BOUNDARY, EXTENSION_TARGET)
WINDOWS = [*summarize.PHASE_WINDOWS, LATE_WINDOW, (START, EXTENSION_TARGET)]
KEYS = write_reports.ROUND_KEY


def extend_summary(root, points, picks, source_completion, completion):
    """Append 15 measured B32 transitions per route to the frozen report rows."""
    frozen, final = (item["terminal_fit_receipts_sha256"] for item in (source_completion, completion))
    source = points[points.active_labels.eq(EXTENSION_BOUNDARY)]
    require({f"{row.method}-{row.seed}": row.fit_receipt_sha256 for row in source.itertuples()} == frozen
            and len(source) == len(frozen) and picks.active_labels.lt(EXTENSION_BOUNDARY).all(),
            "L1005 summary does not bind to the original terminal fits")
    new_points, new_picks = [], []
    for row in source.itertuples():
        method, seed = row.method, row.seed
        key = f"{method}-{seed}"
        route = root / "rounds" / key
        before = getattr(row, SCORE)
        for index in range(FINAL_ROUNDS[EXTENSION_BOUNDARY] + 1, EXTENSION_ROUND + 1):
            labels = START + BATCH * index
            selection = route / f"round_{index - 1:02d}" / "selection_receipt.json"
            fit = route / f"round_{index:02d}" / "fit_receipt.json"
            point = summarize.point(method, seed, read_json(fit), source="V3", new_fit=True, directory=fit)
            batch = summarize.selection_point(method, seed, labels - BATCH, read_json(selection), selection)
            batch["observed_development_gain"] = before - point[SCORE]
            new_points.append(point)
            new_picks.append(batch)
            before = point[SCORE]
        require(new_points[-1]["fit_receipt_sha256"] == final[key], f"L1485 terminal fit changed: {key}")
    points = pd.concat([points, pd.DataFrame(new_points)], ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    picks = pd.concat([picks, pd.DataFrame(new_picks)], ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    write_reports.require_round_keys(points, "continuous L1485 validation", EXTENSION_TARGET)
    write_reports.require_round_keys(picks, "continuous L1485 selection", EXTENSION_TARGET)
    routes = {(method, seed) for method in METHODS for seed in SEEDS}
    budgets = list(range(START, EXTENSION_TARGET + 1, BATCH))
    require(set(points.groupby(KEYS[:2]).groups) == set(picks.groupby(KEYS[:2]).groups) == routes
            and np.isfinite(points[SCORE]).all(), "missing or unexpected V3 trajectory")
    for (method, seed), curve in points.groupby(KEYS[:2]):
        first_fit = START + BATCH * starting_round(method)
        selections = picks[picks.method.eq(method) & picks.seed.eq(seed)]
        require(curve.active_labels.tolist() == budgets and curve.new_main_fits.eq(curve.active_labels.gt(first_fit)).all()
                and selections.active_labels.tolist() == list(range(first_fit, EXTENSION_TARGET, BATCH))
                and selections.new_auxiliary_fits.eq(2 * (method == "hybrid")).all(),
                f"incomplete curve or unexpected fit accounting: {method}-{seed}")
    return points, picks


def matched_statistics(paired):
    result = []
    for (method, start, stop), rows in paired.groupby(["method", "from_labels", "to_labels"], sort=False):
        require(set(rows.seed) == set(SEEDS) and len(rows) == len(SEEDS), "incomplete paired comparison")
        entry = {"method": method, "from_labels": start, "to_labels": stop, "n_paired_seeds": len(rows)}
        for label, column in (("aulc", "delta_aulc_vs_hybrid"), ("terminal", "delta_final_nrmse_vs_hybrid")):
            values = rows[column]
            entry.update({f"{label}_delta_mean": values.mean(), f"{label}_delta_median": values.median(),
                          f"{label}_delta_min": values.min(), f"{label}_delta_max": values.max(),
                          f"{label}_wins": int(values.lt(0).sum()), f"{label}_ties": int(values.eq(0).sum())})
        result.append(entry)
    return pd.DataFrame(result)


def results_text(aulc, paired, thresholds, switches, integrity, compute):
    phase = pd.DataFrame(compute["by_method"])
    body = [
        "# 连续主动学习 V3 至 L1485",
        "",
        f"六种方法、五个固定 seed 均到达 L1485，共 {integrity['trajectories']} 条连续轨迹。"
        f"L1005 至 L1485 新增 {integrity['new_main_fits']} 次主模型拟合和 "
        f"{integrity['new_auxiliary_fits']} 次辅助拟合。整个 V3 共 {integrity['main_fits']} 次主拟合和 "
        f"{integrity['auxiliary_fits']} 次辅助拟合。L1005 checkpoint 复用自先前封存结果。原始测试标签访问为零。",
        "",
        "NRMSE 使用各 seed 的 L333 冻结端点尺度。AULC 在完整实际开发曲线上按标签数积分归一化。"
        "全窗 L333–L1485 包括复用的早期 A100 轨迹。表中的负 Δ 表示同 seed 相对 Hybrid 改善。",
        "",
        "[逐轮与逐端点指标](per_round.csv) · [学习曲线](curves.png) · "
        "[阶段 AULC](stage_aulc.csv) · [配对差值图](paired_differences.png) · "
        "[逐 seed 配对差](paired_vs_hybrid.csv) · [逐轮批次](batches.csv)",
        "",
        "## 开发集表现",
    ]
    names, fmt, table = write_reports.NAMES, write_reports.fmt, write_reports.markdown_table
    lookup = paired.set_index(["method", "from_labels", "to_labels"])
    rows = []
    for (start, stop), window in aulc.groupby(["from_labels", "to_labels"], sort=False):
        stats = window.groupby("method")[["normalized_aulc", "final_nrmse"]].mean().sort_values("normalized_aulc")
        for method, score in stats.iterrows():
            delta = lookup.loc[(method, start, stop)] if method != "hybrid" else None
            pair = [fmt(delta.aulc_delta_mean, signed=True), fmt(delta.terminal_delta_mean, signed=True),
                    f"{delta.aulc_wins}/{len(SEEDS)}", f"{delta.terminal_wins}/{len(SEEDS)}"] if delta is not None else ["—"] * 4
            rows.append([f"L{start}–{stop}", names[method], fmt(score.normalized_aulc), fmt(score.final_nrmse), *pair])
    body.extend(table(["窗口", "方法", "平均 AULC", "平均终点 NRMSE", "ΔAULC", "Δ终点", "AULC 占优 seed", "终点占优 seed"], rows))
    body.extend(["## 首次达到阈值", "", "采用实际预算。未达到的 seed 在 L1485 右截尾。"])
    rows = []
    for (method, cutoff), seeds in thresholds.groupby(["method", "threshold_nrmse"], sort=False):
        observed = seeds.first_observed_labels.dropna()
        rows.append([names[method], fmt(cutoff, 2), f"{len(observed)}/{len(SEEDS)}", fmt(observed.median(), 0)])
    body.extend(table(["方法", "NRMSE 阈值", "达到的 seed", "已达到 seed 的标签预算中位数"], rows))
    body.extend(["[逐 seed 阈值与截尾](thresholds.csv)", "", "## 排序反转", "",
                 "逐 seed 的同方法配对差严格变号计作一次反转。分窗 AULC 和终点各自计算。"])
    late = switches[switches.later_end_labels.eq(EXTENSION_TARGET) & switches.earlier_end_labels.eq(EXTENSION_BOUNDARY)]
    rows = [[row.scope, names[row.method], names[row.reference], fmt(row.mean_first_delta, signed=True),
             fmt(row.mean_later_delta, signed=True), row.first_slower_later_better, row.first_better_later_slower]
            for row in late.itertuples() if "hybrid" in (row.method, row.reference)]
    body.extend(table(["比较", "方法", "参照", "L1005 前差值", "L1485 差值", "落后→占优 seed", "占优→落后 seed"], rows))
    body.extend(["[所有方法的跨阶段反转](longitudinal_reversals.csv)", "", "## 扩展计算成本"])
    costs = phase[phase.phase.eq("phase_3")]
    rows = [[names[row.method], row.main_fits, row.auxiliary_fits, fmt(row.main_training_seconds / 3600, 2),
             fmt(row.auxiliary_training_seconds / 3600, 2), fmt(row.instrumented_pipeline_wall_seconds / 3600, 2),
             fmt(row.main_peak_cuda_bytes / (1024 ** 3), 2)] for row in costs.itertuples()]
    body.extend(table(["方法", "主拟合", "辅助拟合", "主训练累计小时", "辅助训练累计小时",
                       "流水线工件累计小时", "主拟合峰值 GiB"], rows))
    body.extend(["各卡工件计时相加，包含相应 CPU/I/O 开销。辅助训练已包含在采集时长中。"
                 "队列等待和未封存尝试不计入。[逐阶段计算台账](compute_snapshot.json)",
                 "", "[严格局部响应、化学覆盖及数值代理分析](MECHANISM_ANALYSIS.md)"])
    return "\n".join(body) + "\n"


def decision_text(paired):
    late = paired[(paired.from_labels == EXTENSION_BOUNDARY) & (paired.to_labels == EXTENSION_TARGET)]
    full = paired[(paired.from_labels == START) & (paired.to_labels == EXTENSION_TARGET)]
    gains = full[(full.aulc_delta_mean < 0) & (full.terminal_delta_mean < 0)]
    names = write_reports.NAMES
    best = late.sort_values("aulc_delta_mean").iloc[0]
    criteria = "全窗 AULC 和 L1485 终点 NRMSE 的均值"
    signal = ("、".join(names[method] for method in gains.method) + f"的{criteria}均优于 Hybrid。"
              if len(gains) else f"其余方法的{criteria}均未同时优于 Hybrid。")
    return (
        "# L1485 后续研究判定\n\n"
        "本次授权覆盖六种方法各五条完整轨迹，均已在 L1485 封存。后续阶段需另行确定。\n\n"
        f"{signal}"
        f"L1005–L1485 在五种非 Hybrid 方法中的最低配对 AULC 来自 {names[best.method]}，"
        f"相对 Hybrid 的平均差为 {best.aulc_delta_mean:+.4f}，占优 {best.aulc_wins}/{len(SEEDS)} 个 seed。"
        "配对的开发集表现用于选择后续研究假设。\n\n"
        "跨阶段反转可定位待复核预算。同状态分析可进一步检查化学空间覆盖和严格单因素条件对是否解释后段收益。"
        "关于 PureLLM 或结合多策略数据的独立收益仍需要匹配状态下的实验。\n"
    )


def write_extension_report(root, output, authorization_path):
    root, output, authorization_path = (Path(path).resolve() for path in (root, output, authorization_path))
    with threadpool_limits(limits=2):
        integrity = phase_integrity.audit_phase(root, EXTENSION_TARGET, extension_authorization=authorization_path)
        compute = compute_snapshot.collect(root, EXTENSION_TARGET, extension_authorization=authorization_path)
        authorization = read_json(authorization_path)
        completion_path, completion = phase_integrity.phase_completion(root, EXTENSION_TARGET, METHODS)
        source_completion_path = root / "phase_2_completed.json"
        source_report = Path(authorization["source_control"]) / f"reports/sealed_L{EXTENSION_BOUNDARY}"
        source_seal = source_report / "handoff_report_receipt.json"
        seal = read_report_seal(source_report, source_completion_path, EXTENSION_BOUNDARY, METHODS)
        require(seal["test_truth_access_count"] == 0 and sha256_file(source_seal) == authorization["source_report_receipt_sha256"],
                "L1005 report differs from the authorized frozen source")
        require(all(not output.is_relative_to(path) and not path.is_relative_to(output)
                    for path in (root, source_report, authorization_path)), "L1485 report output overlaps a sealed input")
        require(not output.exists() or (output.is_dir() and not any(output.iterdir())), "L1485 report output is not empty")
        source_tables = {name: source_report / "summary" / f"{name}.csv" for name in ("per_round", "batches")}
        require(all(sha256_file(path) == seal["artifacts"][path.relative_to(source_report).as_posix()]
                    for path in source_tables.values()), "L1005 report tables changed")
        points, picks = extend_summary(root, *(write_reports.read_csv(path) for path in source_tables.values()),
                                       read_json(source_completion_path), completion)
        main, auxiliary = int(points.new_main_fits.sum()), int(picks.new_auxiliary_fits.sum())
        require((main, auxiliary) == (integrity["main_fits"], integrity["auxiliary_fits"])
                and compute["counts"] == {"main_fits": main, "auxiliary_fits": auxiliary, "reused_start_fits": len(METHODS) * len(SEEDS)}
                and compute["phase_3_counts"] == {"main_fits": integrity["new_main_fits"],
                                                 "auxiliary_fits": integrity["new_auxiliary_fits"], "reused_start_fits": 0},
                "curve, integrity, and compute accounting disagree")
        output.mkdir(parents=True, exist_ok=True)
        aulc, thresholds, paired = (pd.DataFrame(rows) for rows in summarize.comparisons(points, WINDOWS))
        paired_stats = matched_statistics(paired)
        switches = write_reports.reversals(points, aulc, endpoint_pairs=(
            (525, 813), (813, EXTENSION_BOUNDARY), (525, EXTENSION_BOUNDARY), (525, EXTENSION_TARGET),
            (813, EXTENSION_TARGET), LATE_WINDOW,
        ))
        summarize.plots(points, paired.to_dict("records"), output)
        mechanisms = output / "mechanisms"
        replay = analyze_mechanisms.analyze(root, mechanisms, key_budgets=analyze_mechanisms.KEY_BUDGETS | {1229, EXTENSION_TARGET},
                                             terminal=EXTENSION_TARGET)
        require(replay["counts"]["round_coverage"] == integrity["round_states"], "some sealed fits lack replayed mechanism data")
        details, _ = write_reports.load_mechanisms(mechanisms, points, terminal=EXTENSION_TARGET)
        mechanism, associations, fixed_inputs = write_reports.mechanism_report(details, points, mechanisms, output,
                                                                                late_window=LATE_WINDOW)
    tables = {"per_round": points, "batches": picks, "stage_aulc": aulc, "thresholds": thresholds,
              "paired_vs_hybrid": paired, "paired_summary": paired_stats, "longitudinal_reversals": switches,
              "mechanism_associations": associations}
    for name, data in tables.items():
        data.to_csv(output / f"{name}.csv", index=False)
    (output / "RESULTS.md").write_text(results_text(aulc, paired_stats, thresholds, switches, integrity, compute), encoding="utf-8")
    (output / "NEXT_STAGE_DECISION.md").write_text(decision_text(paired_stats), encoding="utf-8")
    (output / "MECHANISM_ANALYSIS.md").write_text(mechanism + "\nL1485 使用末轮主模型预测。Hybrid K3 的回执来自具有实际采集的源轮。\n",
                                                  encoding="utf-8")
    atomic_json(output / "phase_integrity.json", integrity)
    atomic_json(output / "compute_snapshot.json", compute)
    inputs = {
        completion_path: integrity["completion_sha256"],
        source_completion_path: authorization["source_completion_sha256"],
        source_seal: authorization["source_report_receipt_sha256"],
        authorization_path: integrity["extension_authorization_sha256"],
        **{path: seal["artifacts"][path.relative_to(source_report).as_posix()] for path in source_tables.values()},
        **fixed_inputs,
    }
    require(all(sha256_file(path) == digest for path, digest in inputs.items()), "a sealed input changed during report replay")
    receipt = {
        **{key: integrity[key] for key in (
            "status", "target", "trajectories", "main_fits", "auxiliary_fits", "new_main_fits", "new_auxiliary_fits",
            "test_truth_access_count", "completion_sha256", "extension_authorization_sha256", "source_completion_sha256",
        )},
        "frozen_config_sha256": sha256_file(summarize.CONFIG_PATH),
        "source_report_seal_sha256": authorization["source_report_receipt_sha256"],
        "code_sha256": {Path(file).name: sha256_file(file) for file in (
            __file__, phase_integrity.__file__, compute_snapshot.__file__, summarize.__file__, write_reports.__file__,
            analyze_mechanisms.__file__,
        )},
        "inputs_sha256": {str(path): digest for path, digest in inputs.items()},
        "artifacts_sha256": {path.relative_to(output).as_posix(): sha256_file(path) for path in sorted(output.rglob("*"))
                             if path.is_file()},
        "sealed_curve_rows": len(points), "sealed_acquisition_rows": len(picks),
        "report_fits": 0, "report_new_label_reveals": 0,
    }
    atomic_json(output / "report_receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extension-authorization", type=Path, required=True)
    args = parser.parse_args()
    receipt = write_extension_report(args.run_root, args.output, args.extension_authorization)
    print(json.dumps({key: receipt[key] for key in ("status", "target", "trajectories", "main_fits", "auxiliary_fits")},
                     sort_keys=True))


if __name__ == "__main__":
    main()
