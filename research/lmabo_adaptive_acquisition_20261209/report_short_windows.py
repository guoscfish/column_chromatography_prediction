"""Integrate sealed L429 summaries into origin-stratified development reports."""

import argparse
import csv
from decimal import Decimal
import json
from math import isclose
from pathlib import Path
from statistics import mean

from .preflight import BUDGETS, SEEDS, STUDY


THRESHOLD = 0.005
ORIGINS = {
    "s": ("Scientific 来源", "历史 Astra/xhigh Scientific A1 续跑", "新 Current-U IVR 分叉"),
    "n": ("IVR 来源", "新 Sol/max Scientific 转接与续跑", "历史 V4 Phase A Current-U IVR"),
}
AXES = {
    "EA_fraction": "严格 PE/EA",
    "V/ul": "严格样品量",
    "Volume of loading solvent/ul": "严格上样溶剂体积",
}


def rows(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def keyed(records, key_fields):
    out = {}
    for row in records:
        key = tuple(row[field] for field in key_fields)
        if key in out:
            raise ValueError(f"Duplicate evidence row {key}")
        out[key] = row
    return out


def mean_of(group, field):
    return mean(float(row[field]) for row in group)


def window_stats(group):
    if not group:
        return None
    s_mean, n_mean, oracle = (mean_of(group, column) for column in ("s_aulc", "n_aulc", "oracle_aulc"))
    deltas = [float(row["delta_n_minus_s"]) for row in group]
    return {
        "s_aulc": s_mean, "n_aulc": n_mean, "delta": mean(deltas),
        "s_endpoint": mean_of(group, "s_endpoint_nrmse"), "n_endpoint": mean_of(group, "n_endpoint_nrmse"),
        "s_wins": sum(delta > 0 for delta in deltas), "n_wins": sum(delta < 0 for delta in deltas),
        "n_endpoint_wins": sum(float(row["n_endpoint_nrmse"]) < float(row["s_endpoint_nrmse"]) for row in group),
        "oracle": oracle, "best_fixed": "N" if n_mean < s_mean else "S" if s_mean < n_mean else "S=N",
        "oracle_gain": min(s_mean, n_mean) - oracle,
        "meaningful_s": [int(row["seed"]) for row, delta in zip(group, deltas) if delta >= THRESHOLD],
        "meaningful_n": [int(row["seed"]) for row, delta in zip(group, deltas) if delta <= -THRESHOLD],
    }


def paired_windows(folder, origin):
    pair_file = folder / f"{origin}_origin_paired.csv"
    row_index = keyed(rows(pair_file), ("seed", "end_budget"))
    windows = {budget: [] for budget in BUDGETS[1:]}
    for (seed, budget), row in row_index.items():
        if int(seed) not in SEEDS or int(budget) not in windows or int(row["start_budget"]) != BUDGETS[0]:
            raise ValueError(f"Unregistered seed/window in {pair_file}")
        s, n, oracle, delta = (float(row[k]) for k in ("s_aulc", "n_aulc", "oracle_aulc", "delta_n_minus_s"))
        if not isclose(n - s, delta, abs_tol=1e-12) or not isclose(min(s, n), oracle, abs_tol=1e-12):
            raise ValueError(f"Inconsistent pair summary in {pair_file}")
        windows[int(budget)].append(row)
    seeds = {r["seed"] for r in windows[BUDGETS[-1]]}
    if any({r["seed"] for r in group} != seeds for group in windows.values()):
        raise ValueError(f"{pair_file} has different completed seeds by horizon")
    return {budget: sorted(group, key=lambda row: int(row["seed"])) for budget, group in windows.items()}


def deviations(path, origin, seeds):
    raw = [row for row in rows(path) if int(row["budget"]) == BUDGETS[-1] and int(row["seed"]) in seeds]
    if origin == "n":
        return keyed(raw, ("seed", "axis", "endpoint"))
    index = keyed(raw, ("seed", "axis", "endpoint", "strategy"))
    result = {}
    for (seed, axis, endpoint, arm), s in index.items():
        if arm != "S":
            continue
        n = index[seed, axis, endpoint, "N"]
        if s["strict_level_pairs"] != n["strict_level_pairs"]:
            raise ValueError("S-origin strict development supports differ")
        delta = float(n["difference_mae_ml"]) - float(s["difference_mae_ml"]) if n["difference_mae_ml"] else None
        result[seed, axis, endpoint] = {"delta_n_minus_s": delta}
    return result


def response_table(inputs, cohorts):
    table = ["| 起源 | 物理轴 | ΔMAE V1（支持 seed） | ΔMAE V2（支持 seed） |",
             "| --- | --- | ---: | ---: |"]
    for origin, (name, _, _) in ORIGINS.items():
        folder = inputs[origin]
        complete = {int(r["seed"]) for r in cohorts[origin][BUDGETS[-1]]}
        if not complete:
            continue
        node_rows = [r for r in rows(folder / f"{origin}_origin_learning_nodes.csv")
                     if int(r["budget"]) == BUDGETS[-1] and int(r["seed"]) in complete]
        node_index = keyed(node_rows, ("seed", "strategy"))
        if set(node_index) != {(str(seed), strategy) for seed in complete for strategy in ("S", "N")}:
            raise ValueError("L493 development nodes do not cover all completed pairs")
        endpoint_rmse = []
        for endpoint in ("V1", "V2"):
            s, n = (mean_of([r for r in node_rows if r["strategy"] == arm], f"{endpoint}_rmse") for arm in ("S", "N"))
            endpoint_rmse.append(f"{endpoint} {s:.4f} → {n:.4f} mL")
        table.append(f"| {name} | L493 点预测 RMSE，S → N | {' | '.join(endpoint_rmse)} |")
        response_path = folder / f"{origin}_origin_condition_response.csv"
        if not response_path.is_file():
            table.append(f"| {name} | 严格条件响应 | 未提取 | 未提取 |")
            continue
        per_axis = deviations(response_path, origin, complete)
        for axis, label in AXES.items():
            results = []
            for endpoint in ("V1", "V2"):
                matching = [float(v["delta_n_minus_s"]) for (_, a, ep), v in per_axis.items()
                            if a == axis and ep == endpoint and v["delta_n_minus_s"] not in (None, "")]
                display = f"{mean(matching):+.4f} mL" if matching else "—"
                results.append(f"{display}（{len(matching)}/{len(complete)}）")
            table.append(f"| {name} | {label} | {' | '.join(results)} |")
    return table


def partial_status(path, seed):
    if path is None:
        return "无双轮完成回执"
    status_file = path / f"seed_{seed}_status.json"
    if not status_file.is_file():
        return "无双轮完成回执"
    row = json.loads(status_file.read_text())
    if row["seed"] != seed:
        raise ValueError("N-origin partial status belongs to another seed")
    return f"{row['status']}（round {row['round']}）"


def track_costs(inputs, complete):
    run = inputs["s"] / "s_origin_run_receipts_20261211.json"
    if run.is_file():
        receipts = [receipt for receipt in json.loads(run.read_text()) if receipt["contract"]["seed"] in complete["s"]]
        if {r["contract"]["seed"] for r in receipts} != complete["s"] or len(receipts) != len(complete["s"]):
            raise ValueError("S-origin cost receipts do not cover all completed states")
        fits = [node for receipt in receipts for node in receipt["curve"][1:]]
        banks = [node["acquisition"] for receipt in receipts for node in receipt["curve"][:-1]]
        new_banks = [bank for bank in banks if not bank["gradient_cache_reused"]]
        yield (f"Scientific 来源的已封存 IVR 分支累计 {len(fits)} 次新主拟合、"
               f"{sum(fit['fit_wall_seconds'] for fit in fits):.2f} 秒拟合墙钟，"
               f"{len(new_banks)} 份新 bank、{sum(b['gradient_bank_seconds'] for b in new_banks):.2f} 秒提取。"
               f"该分支 API 为 {sum(r['contract']['api_requests'] for r in receipts)}。")
    n_summary = inputs["n"] / "n_origin_summary.json"
    if n_summary.is_file():
        summary = json.loads(n_summary.read_text())
        if summary["completed_n_origin"] != len(complete["n"]):
            raise ValueError("N-origin resource summary does not match the paired results")
        yield (f"数值来源已封存配对中的 Scientific 路径累计 {summary['sealed_new_scientific_fits']} 次新主拟合、"
               f"{summary['sealed_new_scientific_fit_wall_seconds']:.2f} 秒拟合墙钟。")
    billing_path = inputs["n"] / "scientific_sol_billing_20261211.json"
    if billing_path.is_file():
        billing = json.loads(billing_path.read_text())
        yield (f"Scientific 共 {billing['physical_scientific_attempts']} 次物理请求，"
               f"修复 {billing['repair_attempts']} 次，传输恢复 {billing['transport_recoveries']} 次，"
               f"实扣 {Decimal(billing['settled_scientific_units']):.6f} 网关单位。")


def outcome_report(inputs, cohorts, status_path):
    complete = {origin: {int(row["seed"]) for row in windows[BUDGETS[-1]]} for origin, windows in cohorts.items()}
    parts = [
        "# Phase 0B L429–493 反事实",
        "",
        f"**历史开发证据。** 已封存 {sum(map(len, complete.values()))}/10 个两轮配对状态，"
        "两类起点各计划五个 seed。两个起源的原策略短窗结果在本轮前已公开。"
        "每个配对使用同起点 checkpoint、有序 L/U、冻结 L333 端点尺度和固定 416 行开发集。"
        "实际训练卡与桥接回执单列保留。Phase 1 独立确认与 Phase 2 闭环 pilot 为 NOT_RUN。"
        " [GPFS 状态核验](GPFS_ADMISSION.md) · [运行与授权记录](RUN_20261211.md)",
        "",
        "| 起源 | S 分支 | N 分支 | 双轮封存 |",
        "| --- | --- | --- | ---: |",
    ]
    for origin, (name, scientific, ivr) in ORIGINS.items():
        parts.append(f"| {name} | {scientific} | {ivr} | {len(complete[origin])}/5 |")
    parts += [
        "",
        "## 局部 AULC 与端点",
        "",
        "AULC 越低越好。N−S 为负时，IVR 在该窗口的 AULC 更低。",
        "",
        "| 起源 | 窗口 | S AULC | N AULC | N−S | N 胜 AULC | S / N 终点 NRMSE | Oracle 相对 S / N 的改善 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for origin, (name, _s, _n) in ORIGINS.items():
        for budget, group in cohorts[origin].items():
            metrics = window_stats(group)
            if metrics is None:
                continue
            parts.append(f"| {name} | L429–{budget} | {metrics['s_aulc']:.6f} | {metrics['n_aulc']:.6f} | "
                         f"{metrics['delta']:+.6f} | {metrics['n_wins']}/{len(group)} | "
                         f"{metrics['s_endpoint']:.6f} / {metrics['n_endpoint']:.6f} | "
                         f"{metrics['s_aulc'] - metrics['oracle']:.6f} / {metrics['n_aulc'] - metrics['oracle']:.6f} |")
    for origin, (name, _s, _n) in ORIGINS.items():
        group = cohorts[origin][BUDGETS[-1]]
        if not group:
            continue
        first = {row["seed"]: row for row in cohorts[origin][BUDGETS[1]]}
        parts += [
            "", f"### {name}逐 seed",
            "", "| Seed | L429–461 ΔAULC | L429–493 ΔAULC | L493 S / N NRMSE |",
            "| ---: | ---: | ---: | ---: |",
        ]
        for row in group:
            seed = row["seed"]
            parts.append(f"| {seed} | {float(first[seed]['delta_n_minus_s']):+.6f} | "
                         f"{float(row['delta_n_minus_s']):+.6f} | "
                         f"{float(row['s_endpoint_nrmse']):.6f} / {float(row['n_endpoint_nrmse']):.6f} |")
        metrics = window_stats(group)
        parts += ["", f"L493 的 IVR 终点误差在 {metrics['n_endpoint_wins']}/{len(group)} 个配对中更低。"]
        if len(group) > 1:
            means = [window_stats(group[:i] + group[i + 1:])["delta"] for i in range(len(group))]
            parts.append(f"逐一删去任一封存 seed 后，两轮平均 ΔAULC 为 {min(means):+.6f} 至 {max(means):+.6f}。")
        artifacts = [
            f"[逐 seed 表](evidence/{origin}_origin_paired.csv)",
            f"[逐节点误差](evidence/{origin}_origin_learning_nodes.csv)",
        ]
        for suffix, label in (("learning_curves.png", "学习曲线"), ("paired_aulc.png", "逐 seed 局部 AULC 图"),
                              ("condition_response.csv", "严格条件响应")):
            if (inputs[origin] / f"{origin}_origin_{suffix}").is_file():
                artifacts.append(f"[{label}](evidence/{origin}_origin_{suffix})")
        parts += ["", " · ".join(artifacts)]
    parts += [
        "", "## 端点与严格条件响应", "",
        "严格条件差值 MAE 以 N−S 计。严格样品量保持密度固定，单独报告上样溶剂体积。"
        "每轴只汇总有严格支持且实际完成双臂的 seed。",
        "",
        *response_table(inputs, cohorts),
        "",
        "## 运行分母",
        "",
    ]
    missing = [(origin, seed) for origin, seeds in complete.items() for seed in SEEDS if seed not in seeds]
    if missing:
        parts.extend(
            f"- {ORIGINS[origin][0]} seed {seed} 未形成双轮配对，"
            f"{partial_status(status_path if origin == 'n' else None, seed)}。" for origin, seed in missing
        )
    else:
        parts.append("十个登记起点均具备双轮配对结局。")
    s_delta, n_delta = ({int(row["seed"]): float(row["delta_n_minus_s"])
                         for row in cohorts[origin][BUDGETS[-1]]} for origin in ORIGINS)
    reversed_seeds = [str(seed) for seed in SEEDS if s_delta.get(seed, 0) * n_delta.get(seed, 0) < 0]
    if reversed_seeds:
        parts += ["", f"两类均已封存的 seed 中，双轮 ΔAULC 方向相反的是 {'、'.join(reversed_seeds)}。"]
    parts += [
        "",
        "".join(track_costs(inputs, complete)) + " [计算与费用](COMPUTE_AND_API_COST.md)",
        "",
        "两个起源的 Scientific 模型、推理等级和记忆入口同时变化。每类结果描述当时可执行的两条固定分支。"
        "事后 oracle 对该窗口的两臂取较小 AULC。 [推进判定](NEXT_STAGE_DECISION.md)",
    ]
    return "\n".join(parts) + "\n"


def gate_report(cohorts):
    result = [
        "# 本轮决定",
        "",
        "**独立前瞻 Phase 1 与闭环 Phase 2 保持 NOT_RUN。** L429 现有起点均至少有一个历史分支已公开，"
        "只提供历史开发证据。Scientific 来源的科学专家为 Astra/xhigh，数值来源为 Sol/max。"
        "科学专家版本和记忆入口随起源一同变化，原设计中同一专家的起源交互尚未识别。",
        "",
        "## 按起源复核预先登记的实质改善尺度",
        "",
        "| 起源 | 双轮配对 | IVR 实质胜出 seed | Scientific 实质胜出 seed | Oracle 相对最佳固定臂的改善 | 删任一 seed 后最小 oracle 改善 |",
        "| --- | ---: | --- | --- | ---: | ---: |",
    ]
    for origin, group_by_window in cohorts.items():
        group = group_by_window[BUDGETS[-1]]
        stats = window_stats(group)
        if stats is None:
            result.append(f"| {ORIGINS[origin][0]} | 0/5 | — | — | — | — |")
            continue
        n_winners = "、".join(map(str, stats["meaningful_n"])) or "无"
        s_winners = "、".join(map(str, stats["meaningful_s"])) or "无"
        minimum = min(window_stats(group[:i] + group[i + 1:])["oracle_gain"] for i in range(len(group))) if len(group) > 1 else None
        sensitivity = f"{max(0.0, minimum):.6f}" if minimum is not None else "—"
        result.append(f"| {ORIGINS[origin][0]} | {len(group)}/5 | {n_winners} | "
                      f"{s_winners} | {stats['oracle_gain']:.6f}（自 {stats['best_fixed']}） | {sensitivity} |")
    result += [
        "",
        "实质胜出定义为同窗绝对 AULC 差达到 0.005。完整推进标准另要求至少 8/10 个严格匹配且每种起源至少 4/5，"
        "同一专家定义下两方向各至少两个不同 seed 的实质胜出，局部 oracle 平均节省至少 0.005，"
        "并且删一 seed 后仍为正。表中按实际运行配置分别核对方向和余量，跨起源不合并重算。"
        " [预先登记的门槛](PROTOCOL.md) · [逐 seed 结果与条件响应](PHASE0_COUNTERFACTUAL_RESULTS.md)",
        "",
        "已观察到的反转支持策略效用存在变异。历史代理 gain、覆盖和反馈信号仍缺可部署的前瞻验证，"
        "现有结果无法把瓶颈归因于 LLM 的选择能力。 [已有机制证据](MECHANISM_ANALYSIS.md)",
        "",
        "闭环扩张维持 Hold。进入下一项确认前，需要两条短窗结果都尚未观察的起点、相同版本的科学专家，"
        "在真实收益揭示前冻结 Light 控制器、预算和反馈规则，按原协议评估实际可预测性。"
        " [控制器比较](POLICY_COMPARISON.md)",
    ]
    return "\n".join(result) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=STUDY / "evidence")
    parser.add_argument("--numeric-evidence", type=Path, help="Optional separate location for sealed N-origin outputs")
    parser.add_argument("--n-receipts", type=Path, help="Optional mirrored seed status metadata for incomplete N-origin runs")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = {"s": args.evidence, "n": args.numeric_evidence or args.evidence}
    cohorts = {origin: paired_windows(root, origin) for origin, root in inputs.items()}
    if not any(group[BUDGETS[-1]] for group in cohorts.values()):
        parser.error("No sealed paired outcome exists in either cohort")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "PHASE0_COUNTERFACTUAL_RESULTS.md").write_text(
        outcome_report(inputs, cohorts, args.n_receipts), encoding="utf-8",
    )
    (args.output / "NEXT_STAGE_DECISION.md").write_text(gate_report(cohorts), encoding="utf-8")


if __name__ == "__main__":
    main()
