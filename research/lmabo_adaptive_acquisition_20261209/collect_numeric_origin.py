"""Report Sol/max scientific switching against the published V4 IVR continuation."""

import argparse
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from .collect_short_window import aulc, load_json
from .preflight import BUDGETS, REPO, SEEDS, STUDY, V4, rows


V4_PHASE = V4 / "receipts/completed_v4/phase_A"
METRICS = ("combined_normalized_rmse", "V1_rmse", "V2_rmse", "V1_mae", "V2_mae", "V1_r2", "V2_r2")
SOL = "gpt-6.2-sol"
EFFORT = "max"
ROUTE = "lmabo-n-origin-scientific-sol-max-v1"


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def ordered_sha(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def metrics(record):
    values = {name: float(record[name]) for name in METRICS}
    if not all(isfinite(value) for value in values.values()):
        raise ValueError("development metrics must be finite")
    return values


def archived_ivr_curves(report, repo):
    contract_path = repo / V4_PHASE / "contract.json"
    contract = load_json(contract_path)
    if (contract["phase"] != "A" or contract["start_budget"] != 333 or contract["terminal_budget"] != 525
            or contract["seeds"] != list(SEEDS) or contract["test_truth_access_count"] != 0
            or "current_ivr" not in contract["arms"]["common"]):
        raise ValueError("V4 Phase A IVR contract changed")
    archive = {(int(r["seed"]), int(r["budget"])): r for r in rows(repo, V4 / "results/per_round.csv")
               if r["phase"] == "A" and r["origin"] == "common" and r["method"] == "current_ivr"}
    result = {}
    for seed, entry in report.items():
        anchor = entry["task_d_fit_nodes"][str(BUDGETS[0])]
        v3 = entry["v3_reconciliation"]
        if entry["archive_status"] != "VERIFIED" or v3["status"] != "EXACT_ARCHIVED_L429_STATE":
            raise ValueError(f"seed {seed} has no verified Task D/V3 start")
        route = repo / V4_PHASE / "rounds" / f"common-current_ivr-{seed}"
        nodes = []
        for budget in BUDGETS:
            folder = route / f"round_{(budget - 333) // 32:02d}"
            fit_path = folder / "fit_receipt.json"
            fit = load_json(fit_path)
            checkpoint = fit["fit"]["checkpoint_sha256"]
            expected = anchor if budget == BUDGETS[0] else v3["existing_n_outcome_nodes"][str(budget)]
            public = archive[seed, budget]
            if (fit["seed"] != seed or fit["active_labels"] != budget or fit["method"] != "current_ivr"
                    or fit["test_truth_access_count"] != 0 or fit["reused_stage_a"] is not False
                    or checkpoint != expected["checkpoint_sha256"] or checkpoint != public["checkpoint_sha256"]
                    or file_sha(fit_path) != public["fit_receipt_sha256"]
                    or metrics(fit["validation"]) != metrics(public)
                    or public["gpu_uuid"] != contract["physical_gpu_uuid"]):
                raise ValueError(f"seed {seed} V4 fit changed at L{budget}")
            if budget == BUDGETS[0] and (
                fit["labeled_ids_hash"], fit["pool_ids_hash"]
            ) != (anchor["ordered_l_sha256"], anchor["ordered_u_sha256"]):
                raise ValueError(f"seed {seed} V4 L429 order differs from admitted Task D")
            if budget != BUDGETS[-1]:
                select_path = folder / "selection_receipt.json"
                select = load_json(select_path)
                reveal = load_json(folder / "reveal_receipt.json")
                chosen = select["outgoing_ids"]
                acq = select["acquisition_contract"]
                scope = reveal["label_access"]
                if (len(chosen) != 32 or len(set(chosen)) != 32 or json.loads(public["outgoing_ids"]) != chosen
                        or select["fit_receipt_sha256"] != file_sha(fit_path)
                        or reveal["selection_receipt_sha256"] != file_sha(select_path)
                        or reveal["selected_ids_ordered_hash"] != ordered_sha(chosen)
                        or acq["selected_ids_ordered_hash"] != ordered_sha(chosen)
                        or acq["source_checkpoint_sha256"] != checkpoint
                        or acq["ordered_labeled_ids_hash"] != fit["labeled_ids_hash"]
                        or acq["ordered_pool_ids_hash"] != fit["pool_ids_hash"]
                        or acq["ordered_reference_ids_hash"] != fit["pool_ids_hash"]
                        or scope["requested_rows"] != 32 or not scope["acquisitions_frozen"] or scope["roles"] != "u0"
                        or select["test_truth_access_count"] != 0 or reveal["test_truth_access_count"] != 0):
                    raise ValueError(f"seed {seed} V4 selection/reveal changed at L{budget}")
            nodes.append({"budget": budget, "development": metrics(fit["validation"]),
                          "checkpoint_sha256": checkpoint, "fit_receipt_sha256": file_sha(fit_path),
                          "fit_wall_seconds": fit["fit_wall_seconds"]})
        result[seed] = nodes
    return contract["physical_gpu_uuid"], file_sha(contract_path), result


def live_curve(path, seed, report, archive_sha, anchor):
    finish = load_json(path)
    contract = finish["contract"]
    if contract != load_json(path.with_name(f"seed_{seed}_contract.json")):
        raise ValueError(f"seed {seed} terminal contract changed")
    required = {
        "seed": seed, "experiment_lane": "historical-development", "origin_strategy": "N",
        "executed_strategy": "S", "budgets": list(BUDGETS), "checkpoint": anchor["checkpoint_sha256"],
        "source_gpu_uuid": report["archived_gpu_uuid"],
        "task_d_contract_sha256": report["archive_contract_sha256"]["task_d"],
        "archive_admission_sha256": archive_sha, "test_truth_access_count": 0,
        "model": SOL, "reasoning_effort": EFFORT, "wire_mode": "responses_stream", "route": ROUTE,
        "key_slot": "key_01",
    }
    physical, bridge = contract["physical_gpu_uuid"], contract["bridge_sha256"]
    if (any(contract[key] != value for key, value in required.items()) or not physical.startswith("GPU-")
            or (physical != contract["source_gpu_uuid"] and not sha256_string(bridge))
            or tuple(node["budget"] for node in finish["curve"]) != BUDGETS):
        raise ValueError(f"seed {seed} terminal Sol/max branch does not match admitted origin")
    start = finish["curve"][0]
    if (start["checkpoint_sha256"] != anchor["checkpoint_sha256"]
            or abs(float(start["development"]["combined_normalized_rmse"]) - anchor["development_nrmse"]) > 2e-7):
        raise ValueError(f"seed {seed} branch did not reproduce the L429 checkpoint and score")

    rounds = finish["scientific_attempts"]
    if tuple(record["source_budget"] for record in rounds) != BUDGETS[:-1]:
        raise ValueError(f"seed {seed} terminal is missing accepted scientific rounds")
    evidence = []
    for record in rounds:
        selected = (record["selected_request_sha256"], record["selected_reply_file_sha256"])
        matching = [a for a in record["attempts"] if (a["request_sha256"], a["reply_file_sha256"]) == selected]
        if not all(sha256_string(value) for value in selected) or len(matching) != 1 or len(record["attempts"]) > 2:
            raise ValueError(f"seed {seed} accepted reply is not linked to a recorded response")
        identity = {"provider": "tremend", "requested_model": SOL, "served_model": SOL,
                    "requested_reasoning_effort": EFFORT, "reported_reasoning_effort": EFFORT}
        for attempt in record["attempts"]:
            if (attempt["model"] != SOL or attempt["wire_mode"] != contract["wire_mode"]
                    or attempt["key_slot"] != contract["key_slot"] or not attempt["response_id"]
                    or not sha256_string(attempt["authorization_sha256"])
                    or any(attempt["model_identity"].get(field) != value for field, value in identity.items())):
                raise ValueError(f"seed {seed} provider attestation differs from frozen Sol/max route")
            evidence.append({"seed": seed, "source_budget": record["source_budget"],
                             "provider_model": SOL, "reasoning_effort": EFFORT, "wire_mode": contract["wire_mode"],
                             "job_id": attempt["job_id"], "accepted": attempt is matching[0],
                             "request_sha256": attempt["request_sha256"], "reply_file_sha256": attempt["reply_file_sha256"],
                             "authorization_sha256": attempt["authorization_sha256"]})
    return physical, bridge, finish["curve"], evidence


def sha256_string(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def collect(receipt_dir, admission, repo=REPO):
    report = load_json(admission)
    entries = {entry["seed"]: entry for entry in report["states"] if entry["origin"] == "N"}
    if set(entries) != set(SEEDS):
        raise ValueError("admission report does not cover all registered numerical states")
    files = {seed: receipt_dir / f"seed_{seed}_complete.json" for seed in SEEDS}
    missing = [{"seed": seed, "arm": "S", "status": "NO_COMPLETION_RECEIPT"}
               for seed, path in files.items() if not path.is_file()]
    completed = {seed: path for seed, path in files.items() if path.is_file()}
    if not completed:
        return [], [], [], missing
    archived_gpu, v4_sha, archive = archived_ivr_curves({seed: entries[seed] for seed in completed}, repo)
    admission_sha = file_sha(admission)
    curves, pairs, attempts = [], [], []
    for seed, path in completed.items():
        anchor = entries[seed]["task_d_fit_nodes"][str(BUDGETS[0])]
        physical, bridge, scientific, log = live_curve(path, seed, report, admission_sha, anchor)
        attempts.extend(log)
        nrmse = {}
        for strategy, hardware, nodes, trail in (
            ("S", physical, scientific, "scientific_sol_max_live"),
            ("N", archived_gpu, archive[seed], "current_u_v4_historical"),
        ):
            nrmse[strategy] = []
            for node in nodes:
                evaluated = metrics(node["development"])
                nrmse[strategy].append(evaluated["combined_normalized_rmse"])
                curves.append({"seed": seed, "strategy": strategy, "budget": node["budget"], **evaluated,
                               "checkpoint_sha256": node["checkpoint_sha256"],
                               "fit_receipt_sha256": node["fit_receipt_sha256"], "hardware": hardware,
                               "origin_strategy": "N", "branch_source": trail,
                               "fit_wall_seconds": node["fit_wall_seconds"]})
        nrmse["S"][0] = nrmse["N"][0]
        for h, budget in enumerate(BUDGETS[1:], start=1):
            s, n = (aulc(nrmse[arm][:h + 1]) for arm in ("S", "N"))
            pairs.append({"seed": seed, "start_budget": BUDGETS[0], "end_budget": budget, "rounds": h,
                          "s_aulc": s, "n_aulc": n, "delta_n_minus_s": n - s, "s_endpoint_nrmse": nrmse["S"][h],
                          "n_endpoint_nrmse": nrmse["N"][h], "oracle_aulc": min(s, n), "device_bridge_sha256": bridge,
                          "s_gain_from_anchor": nrmse["S"][0] - nrmse["S"][h],
                          "n_gain_from_anchor": nrmse["N"][0] - nrmse["N"][h],
                          "origin_strategy": "N", "scientific_provider_model": SOL,
                          "scientific_reasoning_effort": EFFORT, "v4_contract_sha256": v4_sha})
    return curves, pairs, attempts, missing


def summarize(pairs):
    windows = []
    for budget in BUDGETS[1:]:
        group = [row for row in pairs if row["end_budget"] == budget]
        deltas = [row["delta_n_minus_s"] for row in group]
        leave_one = [mean(deltas[:i] + deltas[i + 1:]) for i in range(len(deltas))] if len(deltas) > 1 else []
        windows.append({
            "end_budget": budget, "n_paired": len(group),
            "mean_s_aulc": mean(row["s_aulc"] for row in group),
            "mean_n_aulc": mean(row["n_aulc"] for row in group),
            "mean_delta_n_minus_s": mean(deltas),
            "n_aulc_wins": sum(delta < 0 for delta in deltas),
            "s_aulc_wins": sum(delta > 0 for delta in deltas),
            "n_endpoint_wins": sum(row["n_endpoint_nrmse"] < row["s_endpoint_nrmse"] for row in group),
            "leave_one_seed_mean_delta_range": [min(leave_one), max(leave_one)] if leave_one else None,
            "mean_s_endpoint_nrmse": mean(row["s_endpoint_nrmse"] for row in group),
            "mean_n_endpoint_nrmse": mean(row["n_endpoint_nrmse"] for row in group),
            "mean_oracle_aulc": mean(row["oracle_aulc"] for row in group),
            "oracle_gain_vs_S": mean(row["s_aulc"] - row["oracle_aulc"] for row in group),
            "oracle_gain_vs_N": mean(row["n_aulc"] - row["oracle_aulc"] for row in group),
        })
    return windows


def save_csv(path, table):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def save_report(output, summary, pairs):
    complete = summary["completed_n_origin"]
    lines = [
        "# N-origin L429–493 · 开发集反事实",
        "",
        f"科学分叉与历史 IVR 已形成 **{complete}/{len(SEEDS)}** 个双轮配对。"
        "当前科学答卷由 gpt-6.2-sol / max 生成，使用冻结科学校验和数值历史转接。"
        "固定 Current-U IVR 对照采用通过状态核验的 V4 Phase A 历史路径。"
        "配对表逐条保留两侧硬件和桥接摘要。L429 起点权重一致，AULC 以共同起点的归档读数积分。",
        "",
        "| 窗口 | S AULC | N AULC | N−S | N 胜 | S/N 终点 NRMSE | Oracle 相对 S / N 节省 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["windows"]:
        lines.append(
            f"| L429–{row['end_budget']} | {row['mean_s_aulc']:.6f} | {row['mean_n_aulc']:.6f} | "
            f"{row['mean_delta_n_minus_s']:+.6f} | {row['n_aulc_wins']}/{row['n_paired']} | "
            f"{row['mean_s_endpoint_nrmse']:.6f} / {row['mean_n_endpoint_nrmse']:.6f} | "
            f"{row['oracle_gain_vs_S']:.6f} / {row['oracle_gain_vs_N']:.6f} |"
        )
    lines += [
        "",
        "| Seed | L429–461 ΔAULC | L429–493 ΔAULC | L493 S NRMSE | L493 N NRMSE |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    first = {r["seed"]: r for r in pairs if r["end_budget"] == BUDGETS[1]}
    for row in pairs:
        if row["end_budget"] == BUDGETS[-1]:
            lines.append(f"| {row['seed']} | {first[row['seed']]['delta_n_minus_s']:+.6f} | "
                         f"{row['delta_n_minus_s']:+.6f} | {row['s_endpoint_nrmse']:.6f} | "
                         f"{row['n_endpoint_nrmse']:.6f} |")
    pending = "、".join(str(row["seed"]) for row in summary["missing"]) or "无"
    lines += [
        "",
        f"未形成完整配对的 seed 为 **{pending}**，缺失记录按收集时的实际完成回执计。"
        "N−S 为负时 IVR 的局部误差更低。事后 oracle 仅用于本窗两条固定分支的余量估计。",
    ]
    final = summary["windows"][-1]
    if final["leave_one_seed_mean_delta_range"] is not None:
        low, high = final["leave_one_seed_mean_delta_range"]
        lines.append(f"双轮平均 ΔAULC 逐一删去任一完成 seed 后为 {low:+.6f} 至 {high:+.6f}。"
                     f"L493 终点上，IVR 在 {final['n_endpoint_wins']}/{final['n_paired']} 个完整配对中误差更低。")
    lines += [
        "",
        "这五个起点的 IVR 结果此前已公开。本轮用于历史开发，新增 Scientific 结果补充原来缺少的方向。"
        "S-origin 科学对照来自 Astra/xhigh，来源与科学模型和推理等级同时变化，两组差异须按各自实际配置解读。"
        f"已封存科学分支的 {summary['sealed_new_scientific_fits']} 次新主拟合共计 "
        f"{summary['sealed_new_scientific_fit_wall_seconds']:.2f} 秒。物理 API 请求、失败以及实际费用按独立网关账本核对。",
        "",
        "[学习节点与逐端点指标](n_origin_learning_nodes.csv) · [短窗配对](n_origin_paired.csv) · "
        "[已回传的科学请求回执摘要](n_origin_scientific_attempts.csv) · [完成分母及汇总](n_origin_summary.json)",
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--admission", type=Path, default=STUDY / "gpfs_admission_20261211.json")
    parser.add_argument("--output", type=Path, default=STUDY / "evidence")
    args = parser.parse_args()
    curves, pairs, attempts, missing = collect(args.receipts, args.admission)
    summary = {"status": "COMPLETE" if not missing else "PARTIAL" if pairs else "NO_SEALED_OUTCOMES",
               "completed_n_origin": len(SEEDS) - len(missing), "planned": len(SEEDS), "missing": missing}
    if pairs:
        new_fits = [node for node in curves if node["strategy"] == "S" and node["budget"] != BUDGETS[0]]
        summary["sealed_new_scientific_fits"] = len(new_fits)
        summary["sealed_new_scientific_fit_wall_seconds"] = sum(float(node["fit_wall_seconds"]) for node in new_fits)
        summary["windows"] = summarize(pairs)
        args.output.mkdir(parents=True, exist_ok=True)
        for stem, table in (("learning_nodes", curves), ("paired", pairs), ("scientific_attempts", attempts)):
            save_csv(args.output / f"n_origin_{stem}.csv", table)
        (args.output / "n_origin_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        save_report(args.output / "N_ORIGIN_RESULTS.md", summary, pairs)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
