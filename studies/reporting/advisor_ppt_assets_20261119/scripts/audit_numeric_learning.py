#!/usr/bin/env python3
"""Recompute P06/P12/P13 from validation receipts and published branch aggregates."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
AL = ROOT / "studies/active_learning"
HISTORY = AL / "comprehensive_history_diagnostics_20261112"
PRIOR = OUT.parent / "advisor_ppt_20261118"
EPIG = AL / "epig_prediction_oriented_v2_20261117"
IVR = AL / "qgeognn_v2_row_kernel_ivr_b32"
MAXDET = AL / "qgeognn_v2_row_maxdet_b32"
BRANCH = AL / "qgeognn_v2_same_state_branching"
SEEDS = (157, 887, 2357, 6101, 12203)
LONG = ("cw_gradient_lcmd32", "historical_free_mixed_model", "new_free_cw_sol61_xhigh", "nocw")
SHORT = ("random32", "gradient_lcmd32", "numerical_hybrid32", "new_free_cw_sol61_xhigh")
ARMS = ("posterior_epig_conditional_greedy32", "posterior_ivr_conditional_greedy32")
STRATEGIES = ("gradient_lcmd", "kernel_ivr", "gradient_maxdet")
SOURCE_HASHES = {}


def read_bytes(path):
    content = path.read_bytes()
    SOURCE_HASHES[str(path.relative_to(ROOT))] = hashlib.sha256(content).hexdigest()
    return content


def read_csv(path):
    return list(csv.DictReader(read_bytes(path).decode("utf-8").splitlines()))


def read_json(path, expected_hash=None):
    content = read_bytes(path)
    if expected_hash is not None:
        assert SOURCE_HASHES[str(path.relative_to(ROOT))] == expected_hash, path
    return json.loads(content)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def close(a, b, tolerance=2e-13):
    assert math.isclose(float(a), float(b), rel_tol=0, abs_tol=tolerance), (a, b)


def aulc(budgets, errors):
    return math.fsum((right - left) * (before + after) / 2 for left, right, before, after in
                     zip(budgets, budgets[1:], errors, errors[1:])) / (budgets[-1] - budgets[0])


def index(rows, columns):
    result = {tuple(row[column] for column in columns): row for row in rows}
    assert len(result) == len(rows), columns
    return result


def verification_by_window(rows, methods, terminal):
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], int(row["seed"])].append((int(row["budget"]), float(row["nrmse"])))
    assert set(groups) == {(method, seed) for method in methods for seed in SEEDS}
    metrics = []
    for (method, seed), pairs in groups.items():
        budgets, errors = zip(*sorted(pairs))
        assert budgets == tuple(range(333, terminal + 1, 32)), (method, seed)
        rises = sum(second > first for first, second in zip(errors, errors[1:]))
        assert rises, (method, seed)
        metrics.append(dict(method=method, seed=seed, terminal_budget=terminal, n_points=len(pairs),
                            aulc=aulc(budgets, errors), endpoint=errors[-1], rises=rises))
    return metrics


def historical_windows(round_rows):
    source = HISTORY / "tables/round_metrics.csv"
    summary = index(read_csv(PRIOR / "sources/performance_summary.csv"), ("window", "method"))
    exported = read_csv(PRIOR / "sources/performance_curves.csv")
    curve_summary = []
    windows = {}
    for window, methods, terminal in (("short_five_seed", SHORT, 1005), ("long_five_seed", LONG, 1485)):
        comparators = index([r for r in exported if r["window"] == window and r["method"] in methods],
                            ("method", "seed", "budget"))
        if window == "short_five_seed":
            rows = [dict(panel="historical_validation", method=r["method"], seed=r["seed"], budget=r["budget"],
                         nrmse=r["nrmse"], source=str(source.relative_to(ROOT))) for r in round_rows
                    if r["method"] in methods and int(r["budget"]) <= terminal]
            for row in rows:
                match = comparators[(row["method"], row["seed"], row["budget"])]
                close(row["nrmse"], match["nrmse"])
        else:
            backup = index(read_csv(AL / "llm_decision_behavior_audit_20261116/row_curves.csv"),
                           ("method", "seed", "budget"))
            input_paths = {row["source"] for row in comparators.values()}
            originals = {path: index(read_csv(ROOT / path), ("method", "seed", "budget")) for path in input_paths}
            rows = []
            for key, exported_row in comparators.items():
                native_key = key
                if native_key not in originals[exported_row["source"]] and key[0] == "cw_gradient_lcmd32":
                    native_key = ("cw", *key[1:])
                native = originals[exported_row["source"]][native_key]
                close(backup[key]["nrmse"], exported_row["nrmse"])
                close(native.get("validation_nrmse", native.get("validation_combined_normalized_rmse")),
                      exported_row["nrmse"])
                rows.append({key: value for key, value in exported_row.items() if key != "window"})
        metrics = verification_by_window(rows, methods, terminal)
        for method in methods:
            selected = [r for r in metrics if r["method"] == method]
            old = summary[window, method]
            close(mean(r["aulc"] for r in selected), old["aulc_mean"])
            close(mean(r["endpoint"] for r in selected), old["endpoint_mean"])
        windows[window] = rows
        curve_summary.extend(dict(window=window, **r) for r in metrics)
    return windows, curve_summary


def verify_audit(audit, baseline, budget):
    assert audit["train_rows"] == budget and audit["validation_rows"] == 416
    assert audit["initialization_hash"] == baseline["initialization_hash"]
    assert audit["validation_ids_hash"] == baseline["validation_ids_hash"]
    assert audit["initialization_seed"] == int(baseline["initialization_seed"])
    assert audit["test_labels_used_for_fit_or_checkpoint_selection"] == 0
    assert audit["parameter_count"] == 458952 and audit["model_variant"] == "qgeognn_v2"


def gp_trials(baselines, scales):
    manifest = read_json(EPIG / "reporting_manifest.json")
    freeze = read_json(EPIG / "freeze.json")
    assert manifest["status"] == "COMPLETE_L1005" and manifest["test_labels_evaluated"] == 0
    assert manifest["original_five_seed_gate_satisfied"] is False and freeze["old_gate_relaxed"] is False
    initial_contracts = {}
    for seed, baseline in baselines.items():
        contract_path = Path(baseline["source"]).parents[1] / "input_contract.json"
        contract = read_json(ROOT / contract_path, freeze["dependencies"][contract_path.as_posix()])
        for end in ("V1", "V2"):
            close(contract["endpoint_scales"][end], scales[seed][end], tolerance=1e-12)
        initial_contracts[seed] = contract
    reported = index(read_csv(EPIG / "seed_metrics.csv"), ("arm", "seed"))
    path = EPIG / "validation_curves.csv"
    rows = []
    initial = []
    successful = 0
    for rec in read_csv(path):
        seed, budget, round_number = (int(rec[k]) for k in ("seed", "budget", "round"))
        assert budget == 333 + round_number * 32
        baseline = baselines[seed]
        contract = initial_contracts[seed]
        runtime = rec["fit_receipt"]
        receipt_path = Path(runtime.replace("runtime/", "receipts/", 1))
        receipt = read_json(EPIG / receipt_path, manifest["receipt_hashes"][runtime])
        audit_path = receipt_path.with_name("model_fit_audit.json")
        audit_sha = manifest["archived_scientific_receipt_hashes"][audit_path.as_posix()]
        audit = read_json(EPIG / audit_path, audit_sha)
        verify_audit(audit, baseline, budget)
        close(audit["best_validation_combined_normalized_rmse"], rec["combined_nrmse"])
        close(receipt["validation"]["combined_nrmse"], rec["combined_nrmse"])
        assert (receipt["seed"], receipt["arm"], receipt["round"], receipt["budget"]) == (
            seed, rec["arm"], round_number, budget)
        assert receipt["checkpoint_sha256"] == audit["checkpoint_sha256"] == rec["checkpoint_sha256"]
        assert receipt["initialization_hash"] == audit["initialization_hash"]
        rmse_normalized = math.sqrt(mean((float(rec[f"{end}_RMSE"]) / contract["endpoint_scales"][end]) ** 2
                                         for end in ("V1", "V2")))
        close(rmse_normalized, rec["combined_nrmse"])
        assert rec["evaluation_role"] == "validation_checkpoint_selection"
        if round_number == 0:
            assert receipt["reused"] and rec["reused_L333"] == "True"
            assert receipt["fit_audit_sha256"] == baseline["fit_audit_sha256"] == audit_sha
            assert audit["train_ids_hash"] == baseline["train_ids_hash"]
            assert rec["checkpoint_sha256"] == baseline["checkpoint_sha256"]
            initial.append(dict(seed=seed, arm=rec["arm"], checkpoint=rec["checkpoint_sha256"],
                                train_ids_hash=audit["train_ids_hash"], validation_ids_hash=audit["validation_ids_hash"],
                                unlabeled_ids_hash=contract["U_t_ids_hash"],
                                split_hash=contract["training_config"]["split_sha256"],
                                initialization_hash=audit["initialization_hash"], V1_scale=contract["endpoint_scales"]["V1"],
                                V2_scale=contract["endpoint_scales"]["V2"]))
        else:
            assert not receipt["reused"] and rec["reused_L333"] == "False"
            state_path = receipt_path.with_name("state.json")
            state = read_json(EPIG / state_path, manifest["archived_scientific_receipt_hashes"][state_path.as_posix()])
            assert state["training_config"] == contract["training_config"]
            assert not state["training_config"]["test_during_training"] and state["test_labels_used"] == 0
            assert state["L_ids_hash"] == audit["train_ids_hash"]
            assert state["target_scales"] == contract["endpoint_scales"]
            successful += 1
        rows.append(dict(panel="gp_development_validation", method=rec["arm"], seed=seed, budget=budget,
                         nrmse=rec["combined_nrmse"], source=str(path.relative_to(ROOT))))
    assert successful == manifest["successful_fits"] == manifest["target_successful_fits"] == 210
    metrics = verification_by_window(rows, ARMS, 1005)
    paired = defaultdict(dict)
    for row in metrics:
        old = reported[row["method"], str(row["seed"])]
        assert old["complete_L1005"] == "True" and int(old["completed_downstream_fits"]) == 21
        close(row["aulc"], old["AULC_full"])
        close(row["endpoint"], old["NRMSE_L1005"])
        paired[row["seed"]][row["method"]] = row
    deltas = [dict(seed=seed, aulc=paired[seed][ARMS[0]]["aulc"] - paired[seed][ARMS[1]]["aulc"],
                   endpoint=paired[seed][ARMS[0]]["endpoint"] - paired[seed][ARMS[1]]["endpoint"]) for seed in SEEDS]
    close(mean(row["aulc"] for row in deltas), manifest["paired_AULC_mean"])
    assert sum(r["aulc"] < 0 for r in deltas) == 5 and sum(r["endpoint"] < 0 for r in deltas) == 2
    return rows, metrics, deltas, initial


def verify_gp_reference():
    source = EPIG / "reference/report/reference_comparisons.csv"
    rows = [r for r in read_csv(source) if (r["distribution"], r["reference"], r["comparison"]) ==
            ("P1", "full", "epig_vs_ivr")]
    assert {int(r["seed"]) for r in rows} == set(SEEDS) and len(rows) == 5
    correlations = [float(r["spearman"]) for r in rows]
    overlaps = [float(r["greedy32_overlap"]) * 32 for r in rows]
    close(min(correlations), .964184, tolerance=1e-6)
    close(max(correlations), .993901, tolerance=1e-6)
    assert (min(overlaps), max(overlaps)) == (21, 25)
    return rows


def verification_of_extra_methods(baselines):
    supplemental = read_csv(HISTORY / "tables/additional_round_metrics.csv")
    maxdet_by_source = {r["source"]: r for r in supplemental if r["method"] == "gradient_maxdet"}
    maxdet_registry = {int(r["seed"]): int(r["observed_endpoint"]) for r in
                       read_csv(HISTORY / "tables/additional_run_registry.csv") if r["method"] == "gradient_maxdet"}
    rows = []
    results = {"historical_kernel_ivr": {}, "gradient_maxdet": {}}
    for method, study in (("historical_kernel_ivr", IVR), ("gradient_maxdet", MAXDET)):
        curves = {}
        for seed in SEEDS:
            baseline = baselines[seed]
            points = {333: (float(baseline["nrmse"]), baseline["source"])}
            runtime = study / f"runtime/seed_{seed}"
            if method == "gradient_maxdet":
                runtime = runtime / method
            for path in sorted(runtime.glob("round_*/model/fit_audit.json")):
                audit = read_json(path)
                round_number = int(path.parts[-3].split("_")[1])
                budget = 333 + 32 * round_number
                assert budget not in points
                verify_audit(audit, baseline, budget)
                val = audit["best_validation_combined_normalized_rmse"]
                source = str(path.relative_to(ROOT))
                if method == "gradient_maxdet":
                    close(val, maxdet_by_source[source]["nrmse"])
                points[budget] = (val, source)
            terminal = max(points)
            assert sorted(points) == list(range(333, terminal + 1, 32))
            assert terminal == (maxdet_registry[seed] if method == "gradient_maxdet" else 1005)
            curves[seed] = points
        common = min(max(points) for points in curves.values())
        for seed, points in curves.items():
            budgets = tuple(range(333, common + 1, 32))
            errors = [points[budget][0] for budget in budgets]
            results[method][seed] = dict(observed_endpoint=max(points), common_endpoint=common,
                                         validation_aulc=aulc(budgets, errors), validation_endpoint=errors[-1])
            rows.extend(dict(method=method, seed=seed, budget=budget, nrmse=nrmse, source=source)
                        for budget, (nrmse, source) in sorted(points.items()))
    return rows, results


def branch_trials():
    paths = [BRANCH / "results" / filename for filename in
             ("branch_results.csv", "winner_matrix.csv", "validation_metrics.csv")]
    paths.append(BRANCH / "anchor_lineage_audit.csv")
    branches, winners, fits, lineage = (read_csv(path) for path in paths)
    seal = read_json(BRANCH / "postfreeze_artifact_manifest.json")["files"]
    for path in paths:
        name = str(path.relative_to(ROOT))
        assert SOURCE_HASHES[name] == seal[name], name
    key_fields = ("seed", "source_trajectory", "anchor_budget")
    winner_index = index(winners, key_fields)
    lineage_index = index(lineage, key_fields)
    fit_index = index(fits, key_fields + ("strategy", "rollout_step"))
    assert len(fit_index) == 48 and len(branches) == 24 and len(lineage_index) == len(winner_index) == 8
    groups = defaultdict(dict)
    metric_columns = ("NRMSE_plus32", "NRMSE_plus64", "short_AULC")
    winner_columns = ("winner_plus32", "winner_plus64", "winner_short_AULC")
    for row in branches:
        anchor = tuple(row[field] for field in key_fields)
        strategy = row["strategy"]
        assert strategy not in groups[anchor]
        groups[anchor][strategy] = row
        anchor_budget = int(row["anchor_budget"])
        for step in (1, 2):
            assert int(fit_index[anchor + (strategy, str(step))]["active_label_count"]) == anchor_budget + 32 * step
        close(aulc((anchor_budget, anchor_budget + 32, anchor_budget + 64), [float(row[k]) for k in
                   ("NRMSE_anchor", "NRMSE_plus32", "NRMSE_plus64")]), row["short_AULC"])
    plot_rows = []
    for anchor, strategies in sorted(groups.items(), key=lambda item: (int(item[0][0]), int(item[0][2]), item[0][1])):
        assert set(strategies) == set(STRATEGIES)
        assert len({r["NRMSE_anchor"] for r in strategies.values()}) == 1
        expected_round = {"429": 3, "653": 10}[anchor[2]]
        assert int(lineage_index[anchor]["source_round"]) == expected_round
        winners = {name: min(strategies, key=lambda method: float(strategies[method][metric]))
                   for name, metric in zip(winner_columns, metric_columns)}
        for column, winner in winners.items():
            assert winner == winner_index[anchor][column]
        for strategy in STRATEGIES:
            row = strategies[strategy]
            plot_rows.append(dict(**{field: row[field] for field in key_fields}, source_round=expected_round,
                                  source_study=lineage_index[anchor]["source_study"], strategy=strategy,
                                  **{key: row[key] for key in ("NRMSE_anchor", *metric_columns)}, **winners,
                                  first_second_winner_changed=winners["winner_plus32"] != winners["winner_plus64"]))
    rows_once = [row for row in plot_rows if row["strategy"] == STRATEGIES[0]]
    counts = Counter(row["winner_short_AULC"] for row in rows_once)
    changed = sum(row["first_second_winner_changed"] for row in rows_once)
    assert counts == {"gradient_lcmd": 4, "kernel_ivr": 4} and changed == 5
    return plot_rows, counts, changed


def main():
    data_out = OUT / "source_audit"
    plots_out = OUT / "plots"
    round_rows = read_csv(HISTORY / "tables/round_metrics.csv")
    scales = {int(row["seed"]): {end: float(row[end]) for end in ("V1", "V2")} for row in
              read_csv(HISTORY / "tables/normalization_scales.csv")}
    baselines = {int(row["seed"]): row for row in round_rows
                 if row["method"] == "gradient_lcmd32" and row["budget"] == "333"}
    for row in round_rows:
        if row["method"] in SHORT and row["budget"] == "333":
            baseline = baselines[int(row["seed"])]
            for field in ("checkpoint_sha256", "train_ids_hash", "validation_ids_hash", "initialization_hash"):
                assert row[field] == baseline[field]
    history, hist_metrics = historical_windows(round_rows)
    gp_rows, gp_metrics, deltas, initial = gp_trials(baselines, scales)
    gp_reference = verify_gp_reference()
    extra_rows, extras = verification_of_extra_methods(baselines)
    branch_rows, counts, changed = branch_trials()
    write_csv(plots_out / "P12_combined_numeric_panels_plot_data.csv", history["short_five_seed"] + gp_rows)
    write_csv(plots_out / "P13_same_state_winner_heatmap_plot_data.csv", branch_rows)
    write_csv(data_out / "numeric_P06_long_curve_data.csv", history["long_five_seed"])
    random_common = [{key: value for key, value in row.items() if key != "panel"}
                     for row in history["short_five_seed"] if row["method"] == "random32"]
    write_csv(plots_out / "P06_combined_learning_curves_plot_data.csv",
              history["long_five_seed"] + random_common)
    write_csv(data_out / "numeric_learning_seed_metrics.csv", hist_metrics +
              [dict(window="gp_development_validation", **r) for r in gp_metrics])
    write_csv(data_out / "numeric_GP_paired_differences.csv", deltas)
    write_csv(data_out / "numeric_GP_initial_alignment.csv", initial)
    write_csv(data_out / "numeric_GP_L333_reference_diagnostic.csv", gp_reference)
    write_csv(data_out / "numeric_additional_validation_curves.csv", extra_rows)
    report = dict(supplemental_validation=extras, short_aulc_winner_counts=counts, endpoint_winner_changes=changed,
                  source_sha256=SOURCE_HASHES)
    (data_out / "numeric_learning_provenance.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                               encoding="utf-8")
    print(f"Verified {len(hist_metrics)} historical seed metrics and {len(gp_metrics)} completed GP trajectories.")
    print(f"Verified {len(branch_rows)} branch aggregates and {len(initial)} exact L333 receipts.")
    for method, scores in extras.items():
        print(method, [r['observed_endpoint'] for r in scores.values()],
              f"AULC={mean(r['validation_aulc'] for r in scores.values()):.9f}",
              f"endpoint={mean(r['validation_endpoint'] for r in scores.values()):.9f}")


if __name__ == "__main__":
    main()
