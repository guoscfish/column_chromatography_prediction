#!/usr/bin/env python3
"""Build the four-method validation report from published and newly frozen fits."""

import csv
from itertools import combinations
import statistics

import numpy as np
import torch

from run import (
    BUDGETS, HERE, LAST_OLD, METHODS, METRIC, OLD, OLD_END, REPORT, ROOT, RUNTIME, SEEDS, TARGET,
    arm_runtime, atomic_json, lock, now, read_point, rel, require, round_path, seq, sha, stable_hash,
)

REFERENCES = {
    "cw_lcmd": ("cw", ROOT / "studies/active_learning/nocw_vs_cw_lcmd_five_to1485_20261112"
                "/reports/final_five_seed_L1485_20261116/validation_curves.csv"),
    "free_llm": ("new_free_cw_sol61_xhigh", ROOT / "reports/free_cw_final_20261112"
                 "/final_curves_20261112/validation_curves.csv"),
}
DISPLAY = {"random": "Random", "numerical_hybrid32": "Numerical Hybrid",
           "cw_lcmd": "CW-LCMD", "free_llm": "Free LLM"}
WINDOWS = (1005, 1453, 1485)
FIELDS = ["method", "seed", "budget", "validation_nrmse",
          "fit_audit_path", "fit_audit_sha256", "reused_or_new"]


def write_csv(name, rows, fields=None):
    target = REPORT / name
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields if fields is not None else list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)


def load_sources():
    plan = seq._json(HERE / "resume_plan.json")
    audit = seq._json(HERE / "protocol_audit.json")
    context = {seed: seq._json(OLD / "runtime" / f"seed_{seed}/context.json")["contract"] for seed in SEEDS}
    points = {}

    def add(point):
        key = tuple(point[name] for name in ("method", "seed", "budget"))
        need = ("fit_audit_path", "fit_audit_sha256")
        require(key not in points and sha(ROOT / point[need[0]]) == point[need[1]],
                f"duplicate point or audit hash mismatch: {key}")
        points[key] = point

    source_files = {rel(path): sha(path) for path in
                    (HERE / "resume_plan.json", HERE / "protocol_audit.json", HERE / "PRECHECK.md",
                     HERE / "report.py", HERE / "run.py", HERE / "continuation_correction.json")
                    if path.is_file()}
    source_files.update(audit["source_assets"])
    source_files.update(audit["historical_global_freeze"])
    source_files.update({row["path"]: row["sha256"] for row in audit["splits"].values()})
    for point in plan["historical_points"]:
        add(point)
    status = {}
    supervisor_path = RUNTIME / "supervisor_status.json"
    supervisor = seq._json(supervisor_path) if supervisor_path.is_file() else {}
    active = {(method, seed): pid for method, seed, pid in supervisor.get("active", [])}
    exits = supervisor.get("nonzero_exit_codes", {})
    for item in plan["trajectories"]:
        method, seed = item["method"], item["seed"]
        arm = next(key for key, value in METHODS.items() if value == method)
        runtime = arm_runtime(arm, seed)
        path = runtime / "status.json"
        if path.is_file():
            detail = seq._json(path)
        elif (arm, seed) in active:
            detail = {"status": "starting", "phase": "verify_resume"}
        else:
            detail = {"status": "queued" if item["status"] == "ready" else "paused",
                      "failure": item.get("failure")}
        if f"{arm}/{seed}" in exits and detail["status"] != "paused":
            detail.update(status="paused", failure=f"worker exit code {exits[f'{arm}/{seed}']}")
        status[method, seed] = detail
        if item["status"] != "ready":
            continue
        source_files[item["historical_trajectory_freeze"]] = item["trajectory_sha256"]
        source_files.update(item["historical_round_contracts"])
        gap = False
        for index, budget in enumerate(BUDGETS[LAST_OLD + 1:], LAST_OLD + 1):
            directory = round_path(runtime, index)
            marker = directory / "extension_round.json"
            if not marker.is_file():
                gap = True
                continue
            require(not gap, f"noncontiguous completion markers: {marker}")
            record = seq._json(marker)
            seq._assert_protected(directory, record["files"])
            incoming = ROOT / record["incoming_acquisition"]
            acquisition_receipt = seq._json(incoming)
            require(record["incoming_contract_hash"] == stable_hash(acquisition_receipt)
                    and record["test_truth_access_count"] == 0
                    and record["input"] == seq._json(directory / "input_contract.json")
                    and record["input"]["active_label_count"] == budget, f"invalid extension marker: {marker}")
            seq._assert_protected(incoming.parent.parent, acquisition_receipt["files"])
            point = read_point(directory / "model/fit_audit.json", arm, seed, budget,
                               record["input"]["L_t_ids_hash"], context[seed], item["endpoint_initialization_hash"])
            require(point == record["point"], f"saved point differs: {marker}")
            add(point)
            source_files[rel(marker)] = sha(marker)
            source_files[rel(incoming)] = sha(incoming)
    for method, (published_name, csv_path) in REFERENCES.items():
        source_files[rel(csv_path)] = sha(csv_path)
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["method"] != published_name:
                    continue
                seed, budget = int(row["seed"]), int(row["budget"])
                value = float(row["validation_nrmse"])
                audit_path = ROOT / (row.get("fit_audit") or row["source"])
                fit = seq._json(audit_path)
                point = read_point(audit_path, "random", seed, budget, fit["train_ids_hash"], context[seed])
                require(point["validation_nrmse"] == value and point["fit_audit_sha256"] == row["fit_audit_sha256"],
                        f"published value or audit hash differs: {audit_path}")

                checkpoint_path = audit_path.with_name("best.pt")
                checkpoint_digest = sha(checkpoint_path)
                require(checkpoint_digest == fit["checkpoint_sha256"], f"checkpoint hash differs: {checkpoint_path}")
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
                config = seq.seed_config(seed)
                config["split_sha256"] = context[seed]["partition_hash"]
                l0_path = OLD / "runtime" / f"seed_{seed}/lcmd/round_00/model/fit_audit.json"
                l0_fit = seq._json(l0_path)
                require(checkpoint["training_config"] == config
                        and checkpoint["preprocessing"] == context[seed]["preprocessing"]
                        and checkpoint["normalization"] == context[seed]["normalization"]
                        and fit["initialization_hash"] == l0_fit["initialization_hash"]
                        and (budget != 333 or fit["train_ids_hash"] == context[seed]["l0_ids_hash"]),
                        f"published predictor protocol differs: {checkpoint_path}")
                for arm in METHODS.values():
                    baseline = points.get((arm, seed, 333))
                    if baseline:
                        require(baseline["validation_nrmse"] == l0_fit[METRIC]
                                and seq._json(ROOT / baseline["fit_audit_path"])["initialization_hash"]
                                == l0_fit["initialization_hash"], f"shared L333 differs: {arm}/{seed}")
                source_files[rel(checkpoint_path)] = checkpoint_digest
                add({**point, "method": method, "reused_or_new": "reused"})
        for seed in SEEDS:
            require(all((method, seed, b) in points for b in BUDGETS), f"reference incomplete: {method}/{seed}")
    source_files.update({point["fit_audit_path"]: point["fit_audit_sha256"] for point in points.values()})
    return points, source_files, status


def summarize(points, source_files, status):
    def point(method, seed, budget):
        return points[method, seed, budget]["validation_nrmse"]

    def window(method, seed, budget):
        values = [b for b in BUDGETS if b <= budget]
        if all((method, seed, b) in points for b in values):
            scores = [point(method, seed, b) for b in values]
            return scores[-1], float(np.trapezoid(scores, values) / (budget - BUDGETS[0]))
        return None

    means, paired, ppt, progress = [], [], [], []
    horizons = {}
    completed = {}
    for method, name in DISPLAY.items():
        by_seed = {seed: max((row["budget"] for row in points.values()
                             if row["method"] == method and row["seed"] == seed), default=0) for seed in SEEDS}
        horizons[method] = min(by_seed.values())
        completed[method] = sum(budget == TARGET for budget in by_seed.values())
        for seed, budget in by_seed.items():
            info = status.get((method, seed), {"status": "published"})
            progress.append({"method": method, "seed": seed, "last_verified_budget": budget or None,
                             "status": "complete" if budget == TARGET and method not in REFERENCES else info["status"],
                             "next_budget": info.get("next_budget", budget + 32 if budget and budget < TARGET else None),
                             "phase": info.get("phase"), "failure": info.get("failure")})
        for budget in BUDGETS:
            values = [point(method, seed, budget) for seed in SEEDS if (method, seed, budget) in points]
            complete = len(values) == len(SEEDS)
            means.append({"method": method, "budget": budget, "n": len(values), "five_seed_complete": complete,
                          "mean_validation_nrmse": statistics.mean(values) if complete else None,
                          "sample_sd": statistics.stdev(values) if complete else None})
        record = {"method": method, "display_name": name,
                  "matched_horizon": f"L{horizons[method]}" if horizons[method] else None}
        windows = {b: [window(method, seed, b) for seed in SEEDS] for b in WINDOWS}
        for budget in WINDOWS:
            values = windows[budget]
            record[f"mean_nrmse_{budget}"] = statistics.mean(x[0] for x in values) if all(values) else None
        for budget in WINDOWS:
            values = windows[budget]
            record[f"aulc_333_{budget}"] = statistics.mean(x[1] for x in values) if all(values) else None
        record.update(seeds_completed=completed[method], seeds_total=len(SEEDS),
                      notes={"cw_lcmd": "Published CW-gradient LCMD, 2026-11-16",
                             "free_llm": "Published CW-visible Free32 Sol 6.1/xhigh, 2026-11-12"}.get(
                                 method, "Original sequential B32 history and verified continuation"))
        ppt.append(record)

    common = min(horizons.values())
    for a, b in combinations(DISPLAY, 2):
        for budget in WINDOWS:
            pairs = [(seed, window(a, seed, budget), window(b, seed, budget)) for seed in SEEDS]
            valid = [(seed, x, y) for seed, x, y in pairs if x is not None and y is not None]
            matched = len(valid) == len(SEEDS)
            endpoint = [x[0] - y[0] for _, x, y in valid]
            aulc = [x[1] - y[1] for _, x, y in valid]
            paired.append({"method_a": a, "method_b": b, "start_budget": BUDGETS[0], "end_budget": budget,
                           "n_paired": len(valid), "seed_ids": " ".join(str(seed) for seed, _, _ in valid),
                           "strict_five_seed_match": matched,
                           "endpoint_delta_mean_a_minus_b": statistics.mean(endpoint) if matched else None,
                           "endpoint_delta_sample_sd": statistics.stdev(endpoint) if matched else None,
                           "endpoint_wins_a": sum(x < 0 for x in endpoint) if matched else None,
                           "normalized_aulc_delta_mean_a_minus_b": statistics.mean(aulc) if matched else None,
                           "normalized_aulc_delta_sample_sd": statistics.stdev(aulc) if matched else None,
                           "aulc_wins_a": sum(x < 0 for x in aulc) if matched else None})

    counts = {method: {kind: sum(row["method"] == method and row["reused_or_new"] == kind
                                for row in points.values()) for kind in ("reused", "new")} for method in DISPLAY}
    final = all(completed[method] == len(SEEDS) for method in METHODS.values())
    summary = {"captured_shanghai": now(), "status": "complete" if final else "in_progress_or_paused",
               "seeds": SEEDS, "target": TARGET, "all_four_method_matched_horizon": common,
               "five_seed_matched_horizons": horizons, "seeds_completed_at_L1485": completed,
               "verified_point_counts": counts, "stages": ppt, "trajectories": progress,
               "auc_definition": "trapezoidal area over all observed NRMSE points divided by end minus 333",
               "comparison": "same fixed five seeds, row split, budgets, validation IDs, initialization and NRMSE scales",
               "reference_methods": {method: {"source_method": name, "path": rel(path)}
                                     for method, (name, path) in REFERENCES.items()}}
    write_csv("validation_curves.csv", sorted(points.values(), key=lambda row: (
        list(DISPLAY).index(row["method"]), SEEDS.index(row["seed"]), row["budget"])), FIELDS)
    write_csv("five_seed_means.csv", means)
    write_csv("paired_summary.csv", paired)
    write_csv("ppt_summary_table.csv", ppt)
    atomic_json(REPORT / "summary.json", summary)
    atomic_json(REPORT / "source_hashes.json", {"hash_algorithm": "SHA-256", "path_base": "repository root",
                                                "files": dict(sorted(source_files.items()))})
    report_text(summary)


def report_text(summary):
    common = summary["all_four_method_matched_horizon"]
    counts = summary["verified_point_counts"]
    completed = summary["seeds_completed_at_L1485"]
    lines = ["# Random 与 Numerical Hybrid32 五 seed 续跑", "",
             f"统计截至 {summary['captured_shanghai']}。Random 到 L1485 的 seed 为 {completed['random']}/5，"
             f"Numerical Hybrid32 为 {completed['numerical_hybrid32']}/5。", "",
             "| 方法 | 历史验证点 | 新验证点 | L1485 seed |",
             "| --- | ---: | ---: | ---: |"]
    for method, name in DISPLAY.items():
        lines.append(f"| {name} | {counts[method]['reused']} | {counts[method]['new']} | {completed[method]}/5 |")
    lines.extend(["", "Random 和 Numerical Hybrid 的 L333–L1005 来自主线 sequential B32。"
                  "L1037 起逐点标记新训练。CW-LCMD 取 11 月 16 日发布的 CW-gradient LCMD；"
                  "Free LLM 取 11 月 12 日发布的 CW-visible Sol 6.1/xhigh Free32。",
                  "两条对照的每个点均核对原始 fit audit 和 checkpoint 中的 split、预处理、训练配置及初始化。",
                  "", "## 阶段指标", "",
                  "NRMSE 和归一化 AULC 均越低越好。AULC 使用原始验证曲线的梯形积分除以预算跨度。"
                  "空白指标表示该方法在相应窗口尚缺完整的固定五 seed 曲线。", "",
                  "| 方法 | NRMSE L1005 | NRMSE L1453 | NRMSE L1485 | AULC 至 L1005 | AULC 至 L1453 | AULC 至 L1485 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])

    def fmt(value):
        return "—" if value is None else f"{value:.5f}"

    for row in summary["stages"]:
        values = [row[f"{prefix}{budget}"] for prefix in ("mean_nrmse_", "aulc_333_") for budget in WINDOWS]
        lines.append("| " + " | ".join([row["display_name"], *map(fmt, values)]) + " |")
    common_text = f"L333–L{common}" if common else "尚不可用"
    lines.extend(["", f"四方法严格配对的共同窗口为 **{common_text}**。"
                  "CW-LCMD 与 Free LLM 两条已发布曲线可单独严格配对至 L1485。"
                  "两两比较及缺失窗口见 `paired_summary.csv`，差值按 A 减 B。",
                  "", "## 续跑进度", "", "| 方法 | Seed | 已验收预算 | 运行状态 | 中断原因 |",
                  "| --- | ---: | ---: | --- | --- |"])
    for row in summary["trajectories"]:
        if row["method"] in METHODS.values():
            lines.append(f"| {DISPLAY[row['method']]} | {row['seed']} | {row['last_verified_budget'] or '—'} "
                         f"| {row['status']} | {row['failure'] or '—'} |")
    correction = HERE / "continuation_correction.json"
    if correction.is_file():
        lines.extend(["", "Random 157 首次训练 L1037 后，历史预算登记拒绝写入续跑记录。"
                      "续跑入口已登记 L1485 预算序列，保留该 fit 的原始 checkpoint、预测及审计。"])
    stage = {row["method"]: row for row in summary["stages"]}
    short = (stage["random"]["mean_nrmse_1005"], stage["numerical_hybrid32"]["mean_nrmse_1005"])
    if all(value is not None for value in short):
        lines.extend(["", "## 结果解读", "",
                      f"L1005 的 Hybrid 五 seed 均值比 Random 低 {short[0] - short[1]:.5f}。"
                      f"L333–L1005 的 AULC 差为 "
                      f"{stage['random']['aulc_333_1005'] - stage['numerical_hybrid32']['aulc_333_1005']:.5f}。"])
    if common == TARGET:
        endpoint_rank = sorted(stage.values(), key=lambda row: row["mean_nrmse_1485"])
        aulc_rank = sorted(stage.values(), key=lambda row: row["aulc_333_1485"])
        lines.append("L1485 终点 NRMSE 从低到高为 " + "、".join(row["display_name"] for row in endpoint_rank)
                     + "。L333–L1485 AULC 从低到高为 "
                     + "、".join(row["display_name"] for row in aulc_rank) + "。")
    lines.extend(["", "## 汇报口径", "",
                  f"PPT 的四方法配对表使用 {common_text} 内的 NRMSE 和 AULC。"
                  "不同终点的曲线可以同轴展示，各方法画到其五 seed 共同完成的预算。"
                  "长窗阶段统计使用 `ppt_summary_table.csv` 中已有值，缺值保留。",
                  ""])
    tmp = REPORT / "REPORT.tmp"
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(REPORT / "REPORT.md")


if __name__ == "__main__":
    REPORT.mkdir(parents=True, exist_ok=True)
    with lock(RUNTIME / "report.lock"):
        summarize(*load_sources())
