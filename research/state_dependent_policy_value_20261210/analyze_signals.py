"""Read-only, seed-level audit of pre-acquisition signals against development outcomes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESEARCH = ROOT / "research"
STUDIES = ROOT / "studies/active_learning"
HISTORY = RESEARCH / "model_misspecification_scientific_al_20261207/results"
EARLY = RESEARCH / "llm_numerical_overnight_20261205/results"
REVISION = RESEARCH / "llm_numerical_revision_stagewise_20261206"
V4 = STUDIES / "numerical_al_v4_method_improvement_20261202"
V5 = RESEARCH / "numerical_al_v5_training_dynamics_20261208/results"
EVIDENCE = STUDIES / "numerical_al_v5_comprehensive_20261209/results/task_e_history"
TASK_E = HERE / "task_e_results/batches.csv"
SPLITS = STUDIES / "qgeognn_v2_row_sequential_b32/splits"
SEEDS = (157, 887, 2357, 6101, 12203)
TASK_E_BUDGETS = (333, 653, 1005)
TASK_E_SIGNALS = {
    "Current-U IVR": "current_ivr", "Ensemble IVR": "ensemble_ivr", "QBC": "qbc",
    "Chemical coverage": "chemical_mean", "Latent coverage": "latent_mean",
    "Strict EA contrasts": "ea_pairs", "Strict volume contrasts": "sample_volume_pairs",
    "Strict solvent loading volume contrasts": "Volume of loading solvent/ul_pairs",
    "Strict flow contrasts": "Flow mL/min_pairs", "Strict loading solvent contrasts": "loading solvent_pairs",
}
INPUTS = {}
SIGNALS = []


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    payload = path.read_bytes()
    try:
        relative = str(path.relative_to(ROOT))
    except ValueError:
        relative = str(path)
    INPUTS[relative] = hashlib.sha256(payload).hexdigest()
    return payload.decode("utf-8")


def table(path):
    return list(csv.DictReader(read(path).splitlines()))


def index(rows, *keys):
    indexed = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        verify(key not in indexed, f"Repeated archive row {key}")
        indexed[key] = row
    return indexed


def number(row, key):
    value = row.get(key)
    return float(value) if value not in (None, "") else None


def diff(left, right, key):
    a, b = number(left, key), number(right, key)
    return None if a is None or b is None else a - b


def group(rows, *keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    return grouped


def ranks(values):
    ordered = sorted(range(len(values)), key=values.__getitem__)
    out = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[start]] == values[ordered[end]]:
            end += 1
        for i in ordered[start:end]:
            out[i] = (start + end + 1) / 2
        start = end
    return out


def spearman(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    ranked_x, ranked_y = ranks(x), ranks(y)
    xmean, ymean = mean(ranked_x), mean(ranked_y)
    dx, dy = [v - xmean for v in ranked_x], [v - ymean for v in ranked_y]
    return sum(a * b for a, b in zip(dx, dy)) / math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))


def sign(x, tolerance=1e-10):
    return int(x > tolerance) - int(x < -tolerance)


def emit_signals(state, features):
    for name, value in features.items():
        if value is not None:
            verify(math.isfinite(value), f"Nonfinite feature {name}")
            SIGNALS.append({**state, "signal": name, "signal_value": value})


def pair_counts(rows, arm_left, arm_right, seed, budget):
    result = {}
    axes = {
        "EA_fraction": "strict_ea", "V/ul": "strict_sample_volume",
        "Volume of loading solvent/ul": "strict_loading_solvent_volume",
        "Flow mL/min": "strict_flow", "loading solvent": "strict_loading_solvent",
    }
    for axis, label in axes.items():
        a, b = [rows[(arm, str(seed), str(budget), axis)] for arm in (arm_left, arm_right)]
        result[label + "_pairs_diff"] = sum(diff(a, b, key) for key in ("batch_to_L_pairs", "batch_internal_pairs"))
    return result


def bind_l525_batches(history):
    import numpy as np
    from analyze_horizon import ARCHIVE, original_receipts, stable

    verified = table(HERE / "horizon_l557_menu.csv")
    archive = original_receipts()
    INPUTS[str(ARCHIVE.relative_to(ROOT))] = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    states = index(table(HERE / "horizon_state_receipts.csv"), "cohort", "seed")
    rows = index(history, "study", "seed", "budget", "arm")
    verify(len(verified) == 25 and len(index(verified, "origin", "seed", "arm")) == 25,
           "Expected 25 verified Historical and Scientific L525 arm transitions")
    splits = {}
    for seed in SEEDS:
        path = SPLITS / f"row_seed_{seed}.csv"
        covariates = table(path)
        for cohort in ("Historical", "Scientific"):
            verify(INPUTS[str(path.relative_to(ROOT))] == states[cohort, str(seed)]["split_file_sha256"],
                   f"Frozen split digest differs for L525 {cohort} {seed}")
        splits[str(seed)] = (
            {int(row["canonical_index"]): row["sample_id"] for row in covariates},
            {row["sample_id"]: row["canonical_smiles"] for row in covariates},
        )
    for row in verified:
        cohort, seed, arm = row["origin"], row["seed"], row["arm"]
        original = rows[(f"{cohort} Stagewise", seed, "525", arm)]
        verify(row["qualification"] == "receipt_and_order_verified"
               and row["source_checkpoint_sha256"] == original["checkpoint_sha256"]
               and abs(diff(row, original, "nrmse_after")) < 1e-12,
               f"L525 arm receipt does not bind score {cohort} {seed} {arm}")
        in_archive = row["receipt_root"] + "/round_06"
        canonical, smiles = splits[seed]
        batch = json.loads(row["batch_ids"])
        labeled = [canonical[int(i)] for i in np.load(
            io.BytesIO(archive[in_archive + "/labeled_indices.npy"]), allow_pickle=False
        )]
        verify(len(labeled) == 525 and len(set(batch)) == 32
               and not set(batch) & set(labeled) and stable(labeled) == row["ordered_l_sha256"]
               and stable(batch) == row["batch_ordered_sha256"],
               f"L525 raw batch and labeled IDs differ for {cohort} {seed} {arm}")
        before = {smiles[sample] for sample in labeled}
        planned = {smiles[sample] for sample in batch}
        original.update({
            "B32_ordered_hash": row["batch_ordered_sha256"], "batch_molecules": float(len(planned)),
            "new_batch_molecules": float(len(planned - before)), "ordered_L_sha256": row["ordered_l_sha256"],
            "ordered_U_sha256": row["ordered_u_sha256"],
        })
        if cohort == "Scientific":
            original["proxy_evidence"] = "Verified L525 source and B32; complete matched dual-arm IVR gain unavailable"


def pair_panels(history):
    keys = ("study", "seed", "budget", "arm")
    batches = index(history, *keys)
    receipt = json.loads(read(REVISION / "results/b/request_pair_audit.json"))
    revision = index(table(REVISION / "results/b/per_seed.csv"), "seed", "arm")
    dependencies = group(table(REVISION / "results/b/science_dependencies.csv"), "seed", "arm")
    task_d_counts = index(table(EARLY / "task_d/formal_L429_20261206/batch_condition_pairs.csv"),
                          "arm", "seed", "budget", "axis")
    historical_counts = index(table(EARLY / "task_b/L813/strict_batch_condition_pairs.csv"),
                              "method", "seed", "budget", "axis")
    v4_ids = index(table(V4 / "behavior/accepted_batch_ids.csv"), "method", "seed", "active_labels")
    v4_features = index(table(V4 / "behavior/round_behavior.csv"), "method", "seed", "active_labels")
    v4_counts = index(table(V4 / "behavior/strict_condition_pairs.csv"), "method", "seed", "active_labels", "axis")
    old_feedback = index(table(V4 / "longitudinal/purellm_memory_feedback_repair.csv"), "seed", "active_labels")
    pool = index(table(HISTORY / "history_candidate_support.csv"), "method", "seed", "budget")
    old = index(table(EARLY / "task_b/L813/per_round.csv"), "method", "seed", "budget")
    scientific = index(table(REVISION / "results/a/five_seed_with_supplemental_2357/a_per_round.csv"),
                       "arm", "seed", "budget")
    states = []
    panels = [
        ("A", "LLM-first", 333, "A", "B", "same Task D A:B trained controls, counted once"),
        ("A", "V4 common", 333, "current_ivr", "purellm_replay", "V4 same-protocol historical proposal replay"),
        ("A", "Historical Stagewise", 525, "handoff_ivr", "historical_replay", "Historical L525 raw fit, selection, reveal, and ordered indices verified"),
        ("A", "Scientific Stagewise", 525, "switch", "pure", "Scientific L525 raw fit, selection, reveal, and ordered indices verified, including supplemental 2357"),
        ("B", "LLM-first", 333, "F", "E", "paired request hash audit and shared Task D source"),
    ]
    for target, cohort, budget, left, right, qualification in panels:
        for seed_num in SEEDS:
            seed, depth = str(seed_num), str(budget)
            a, b = (batches[(cohort, seed, depth, arm)] for arm in (left, right))
            verify(a["checkpoint_sha256"] and a["checkpoint_sha256"] == b["checkpoint_sha256"],
                   f"Different source checkpoint for {cohort} {seed} {left}:{right}")
            benefit = diff(b, a, "nrmse_after")
            scores = [number(row, "full_current_u_gain") for row in (a, b)]
            ratio = (scores[0] - scores[1]) / max(map(abs, scores)) if None not in scores else None
            state = {
                "target": target, "cohort": cohort, "budget": budget, "seed": seed_num,
                "left_arm": left, "right_arm": right, "benefit_left_nrmse": benefit,
                "left_wins": sign(benefit), "source_checkpoint_sha256": a["checkpoint_sha256"],
                "left_B32_ordered_sha256": a["B32_ordered_hash"], "right_B32_ordered_sha256": b["B32_ordered_hash"],
                "proxy_evidence_left": a["proxy_evidence"], "proxy_evidence_right": b["proxy_evidence"],
                "qualification": qualification, "right_nrmse": number(b, "nrmse_after"),
                "left_nrmse": number(a, "nrmse_after"), "left_full_current_u_gain": scores[0],
                "right_full_current_u_gain": scores[1], "proxy_relative_advantage_left": ratio,
                "left_batch_distinct_molecules": number(a, "batch_molecules"),
                "right_batch_distinct_molecules": number(b, "batch_molecules"),
                "left_batch_new_molecules": number(a, "new_batch_molecules"),
                "right_batch_new_molecules": number(b, "new_batch_molecules"),
            }
            states.append(state)
            features = {
                "full_current_u_relative_advantage": ratio,
                "new_molecules_diff": diff(a, b, "new_batch_molecules"),
                "distinct_batch_molecules_diff": diff(a, b, "batch_molecules"),
                "chemical_mean_coverage_gain_diff": diff(a, b, "chemical_mean_reduction_fraction"),
                "latent_mean_coverage_gain_diff": diff(a, b, "latent_mean_reduction_fraction"),
                "chemical_nearest_mean_reduction_diff": diff(b, a, "chemical_reference_nearest_mean"),
            }
            if target == "B":
                req = receipt["seed_evidence"][seed]
                verify(req["status"] == "MATCHED" and req["observations"] == budget, f"E/F input mismatch for {seed}")
                for arm, batch in ((left, a), (right, b)):
                    fitted = revision[(seed, arm)]
                    verify(bool(fitted["fit_receipt_sha256"])
                           and math.isclose(number(fitted, "combined_normalized_rmse"), number(batch, "nrmse_after"),
                                            rel_tol=0, abs_tol=1e-12),
                           f"Unbound E/F outcome for {seed} {arm}")
                features.update({key: float(req[key]) for key in (
                    "eligible_candidates", "context_only_candidates", "protected_dependencies")})
                features["valid_dependency_new_diff"] = sum(
                    multiplier * sum(row["status"] == "added_verified" for row in dependencies[(seed, arm)])
                    for multiplier, arm in ((1, left), (-1, right))
                )
                features["preserved_dependency_diff"] = sum(
                    multiplier * sum(row["status"] == "preserved" for row in dependencies[(seed, arm)])
                    for multiplier, arm in ((1, left), (-1, right))
                )
                features["proposed_swaps_diff"] = diff(revision[(seed, left)], revision[(seed, right)], "actual_swaps")
                state["request_common_input_sha256"] = req["common_input_sha256"]
            elif cohort == "LLM-first":
                for arm, batch in ((left, a), (right, b)):
                    control = batches[("Task D", seed, depth, arm)]
                    verify(all(batch[key] == control[key] for key in (
                        "checkpoint_sha256", "B32_ordered_hash", "nrmse_after", "full_current_u_gain")),
                        f"Duplicated Task D controls differ for {seed} {arm}")
                features.update(pair_counts(task_d_counts, left, right, seed, budget))
            elif cohort == "V4 common":
                methods = ("gradient_ivr32", "purellm_astra_a7_m2")
                local = [v4_ids[(method, seed, depth)] for method in methods]
                for identity, expected in zip(local, (a, b)):
                    verify(identity["source_checkpoint_sha256"] == expected["checkpoint_sha256"]
                           and identity["ordered_ids_sha256"] == expected["B32_ordered_hash"],
                           f"V4 geometry is for a different batch: {seed} {identity['method']}")
                geometry = [v4_features[(method, seed, depth)] for method in methods]
                for typ in ("chemical", "latent"):
                    features[typ + "_mean_coverage_gain_diff"] = diff(*geometry, typ + "_mean_reduction_fraction")
                features.update(pair_counts(v4_counts, *methods, seed, budget))
            elif cohort == "Historical Stagewise":
                feedback = old_feedback[(seed, depth)]
                verify(feedback["checkpoint_sha256"] == a["checkpoint_sha256"]
                       and all(old[(arm, seed, depth)]["checkpoint_sha256"] == a["checkpoint_sha256"]
                               for arm in (left, right)),
                       f"Historical L525 lagged feedback is unbound for {seed}")
                state["source_ordered_L_sha256"] = feedback["ordered_L_sha256"]
                state["source_ordered_U_sha256"] = feedback["ordered_U_sha256"]
                features["lagged_prequential_V1_mae_ml"] = number(feedback, "previous_batch_V1_mae_ml")
                features["lagged_prequential_V2_mae_ml"] = number(feedback, "previous_batch_V2_mae_ml")
                support = pool[("historical_purellm", seed, depth)]
                verify(number(support, "current_u_rows") == number(feedback, "reference_rows") - (budget - 333),
                       f"Historical L/U pool dimensions differ for {seed}")
                features["u_rows_on_unseen_molecules_fraction"] = (
                    number(support, "u_rows_on_unseen_molecules") / number(support, "current_u_rows")
                )
                features["chemical_u0_current_u_total_variation"] = number(support, "u0_to_current_tv:canonical_smiles")
                features.update(pair_counts(historical_counts, left, right, seed, budget))
            elif cohort == "Scientific Stagewise":
                for arm in (left, right):
                    verify(scientific[(arm, seed, depth)]["checkpoint_sha256"] == a["checkpoint_sha256"],
                           f"Scientific L525 is unbound for {seed}")
            if budget == 525:
                for key in ("ordered_L_sha256", "ordered_U_sha256"):
                    verify(a[key] == b[key] == state.get("source_" + key, a[key]),
                           f"L525 ordered support differs for {cohort} {seed}")
                    state["source_" + key] = a[key]
            emit_signals({key: state[key] for key in ("target", "cohort", "budget", "seed", "benefit_left_nrmse")},
                         features)
    return states


def compatible_rows(rows, score_col, outcome_col, identity_col):
    seen = {}
    eligible = []
    for row in rows:
        score, outcome = number(row, score_col), number(row, outcome_col)
        if score is None or outcome is None:
            continue
        batch = row.get(identity_col)
        if batch and batch in seen:
            old_score, old_outcome = seen[batch]
            verify(math.isclose(old_score, score, rel_tol=1e-8, abs_tol=1e-10)
                   and math.isclose(old_outcome, outcome, rel_tol=0, abs_tol=1e-10),
                   "Identical ordered batch has different same-protocol score or outcome")
            continue
        if batch:
            seen[batch] = (score, outcome)
        eligible.append((row, score, outcome))
    return eligible


def menu_rank(cohort, seed, budget, rows, selectors, outcome_col, identity_col, formal=False):
    summaries = []
    for signal, score_column in selectors.items():
        values = compatible_rows(rows, score_column, outcome_col, identity_col)
        x, y = [v[1] for v in values], [v[2] for v in values]
        direction = []
        proxy_gaps = []
        agreements = []
        for a, b in combinations(values, 2):
            if formal:
                proxy_sign, outcome_sign = sign(a[1] - b[1], 1e-12), sign(a[2] - b[2], 1e-12)
            else:
                proxy_sign = 0 if math.isclose(a[1], b[1], rel_tol=1e-8, abs_tol=1e-10) else sign(a[1] - b[1])
                outcome_sign = sign(a[2] - b[2])
            match = proxy_sign * outcome_sign
            direction.append(match)
            if match:
                proxy_gaps.append(abs(a[1] - b[1]) / max(abs(a[1]), abs(b[1])))
                agreements.append(int(match == 1))
        pos, neg = direction.count(1), direction.count(-1)
        summaries.append({
            "cohort": cohort, "seed": int(seed), "budget": int(budget), "batch_signal": signal,
            "archived_rows": len(rows), "scored_distinct_rows": len(values),
            "rank_spearman": spearman(x, y), "agree_pairs": pos, "reverse_pairs": neg,
            "tie_pairs": direction.count(0), "pair_sign_agreement": pos / (pos + neg) if pos + neg else None,
            "relative_margin_vs_pair_correctness_rho": (
                spearman(proxy_gaps, agreements) if signal == "Current-U IVR" else None
            ),
            "all_menu_arms_scored": len(values) == len({r.get(identity_col) or i for i, r in enumerate(rows)}),
        })
    return summaries


def task_e_archive(path):
    raw = read(path)
    receipt = json.loads(read(path.with_name("receipt.json")))
    declared = receipt["outputs"][path.name]
    states = {f"{seed}:{budget}" for seed, budget in product(SEEDS, TASK_E_BUDGETS)}
    verified = {state for shard in receipt["shards"] for state in shard["verified_complete_states"]}
    verify(hashlib.sha256(raw.encode()).hexdigest() == declared["sha256"]
           and declared["rows"] == receipt["counterfactual_fits"] == 180
           and receipt["states_complete"] == len(states)
           and verified == states
           and not receipt["required_states_excluded_or_pending"]
           and receipt["sealed_test_label_access_count"] == 0, "Task E completion receipt differs from official CSV")
    rows = list(csv.DictReader(raw.splitlines()))
    batches = group(rows, "seed", "budget", "menu_sha256")
    verify(len(rows) == 180 and {f"{s}:{b}" for s, b, _ in batches} == states and len(batches) == len(states),
           "Task E normalized rows do not cover the official 15 distinct states")
    for (seed, budget, _), arms in batches.items():
        verify(len(arms) == len({r["batch_set_sha256"] for r in arms}) == 12
               and len({r["arm"] for r in arms}) == 12
               and all(math.isclose(number(r, "before_combined") - number(r, "after_combined"),
                                    number(r, "gain_combined"), rel_tol=0, abs_tol=1e-12) for r in arms),
               f"Task E complete state has malformed normalized arms: {seed}:{budget}")
    return batches


def rank_panels(history, task_e):
    ranks_by_state = []
    for (cohort, seed, budget), rows in group(history, "study", "seed", "budget").items():
        # Task D A/B/C are contained in LLM-first, so count their panel only through the larger menu.
        if cohort != "Task D":
            ranks_by_state.extend(menu_rank(cohort, seed, budget, rows, {"Current-U IVR": "full_current_u_gain"},
                                            "nrmse_gain", "B32_ordered_hash"))
    selectors = {
        "Current-U IVR": "gradient_ivr_relative_risk_reduction", "Ensemble IVR": "ensemble_ivr_relative_risk_reduction",
        "Chemical coverage": "fixed_reference_coverage_gain_fraction", "Latent coverage": "latent_reference_coverage_gain_fraction",
        "Strict EA L contrasts": "EA_fraction_batch_to_L_pairs", "Strict volume L contrasts": "V/ul_batch_to_L_pairs",
        "Strict solvent loading volume L contrasts": "Volume of loading solvent/ul_batch_to_L_pairs",
        "Strict flow L contrasts": "Flow mL/min_batch_to_L_pairs",
        "Strict loading solvent L contrasts": "loading solvent_batch_to_L_pairs",
    }
    v2 = table(EVIDENCE / "v2_same_state_features.csv")
    for (seed,), rows in group(v2, "seed").items():
        for key in ("checkpoint_sha256", "L_ids_hash", "U_ids_hash"):
            verify(len({r[key] for r in rows}) == 1 and bool(rows[0][key]), f"V2 mixed {key} for {seed}")
        ranks_by_state.extend(menu_rank("V2 first-batch menu", seed, 333, rows, selectors,
                                        "validation_nrmse_gain", "ordered_ids_sha256"))
    guarded = group(table(V5 / "followup_trial_analysis/frozen_arm_results.csv"), "seed")
    root = V5 / "followup_trials"
    seal = json.loads(read(root / "cohort_seal.json"))
    for seed in SEEDS:
        menu_raw = read(root / f"seed_{seed}/menu.json")
        menu = json.loads(menu_raw)
        verify(hashlib.sha256(menu_raw.encode()).hexdigest() == seal["menus"][str(seed)]
               and seal["current_candidate_labels_read_during_selection"] == 0
               and all(menu[k] == 0 for k in ("current_U_labels_read", "direct_risk_reference_labels_read", "sealed_test_label_access"))
               and menu["teacher_audit"]["test_or_development_labels_read"] == 0, f"Guarded seal invalid for {seed}")
        rows = guarded[(str(seed),)]
        verify(len(rows) == 4 and all(row["checkpoint_sha256"]
                                      and row["menu_sha256"] == seal["menus"][str(seed)] for row in rows),
               f"Guarded outcomes not bound to menu {seed}")
        completion = json.loads(read(root / f"seed_{seed}/complete.json"))
        verify(completion["menu_sha256"] == seal["menus"][str(seed)]
               and completion["sealed_test_label_access"] == 0
               and set(completion["arm_results"]) == set(menu["menu"]), f"Incomplete guarded state for {seed}")
        variants = menu["scenario"]["scores"]
        for row in rows:
            choice = row["choice"]
            result_raw = read(root / f"seed_{seed}/{choice}/result.json")
            result = json.loads(result_raw)
            verify(hashlib.sha256(result_raw.encode()).hexdigest() == completion["arm_results"][choice]
                   and result["checkpoint_sha256"] == row["checkpoint_sha256"]
                   and result["menu_sha256"] == completion["menu_sha256"],
                   f"Guarded fit receipt mismatch for {seed}:{choice}")
            row["negative_nrmse"] = -number(row, "combined_normalized_rmse")
            row["batch_identity"] = menu["menu"][choice]["ids_sha256"]
            for variant, values in variants.items():
                row[variant] = values[choice]["gain"]
        ranks_by_state.extend(menu_rank("Prior V5 guarded", seed, 525, rows,
                                        {f"Ridge scenario {variant}": variant for variant in variants},
                                        "negative_nrmse", "batch_identity"))
    for (seed, budget, _), arms in task_e.items():
        ranks_by_state.extend(menu_rank("Task E formal", seed, budget, arms, TASK_E_SIGNALS,
                                        "gain_combined", "batch_set_sha256", formal=True))
    return ranks_by_state


def task_e_proxy_qualification(task_e):
    """Compare IVR correctness when a second fixed score agrees or disagrees with IVR."""
    observations = []
    for (seed, budget, _), arms in task_e.items():
        for label, field in TASK_E_SIGNALS.items():
            if label == "Current-U IVR":
                continue
            cases = {"agree": [], "disagree": [], "tied": []}
            for a, b in combinations(arms, 2):
                ivr = sign(diff(a, b, "current_ivr"), 1e-12)
                outcome = sign(diff(a, b, "gain_combined"), 1e-12)
                cue = sign(diff(a, b, field), 1e-12)
                if not (ivr and outcome):
                    continue
                condition = "tied" if cue == 0 else "agree" if ivr == cue else "disagree"
                cases[condition].append(int(ivr == outcome))
            for condition, values in cases.items():
                observations.append({
                    "seed": int(seed), "budget": int(budget), "second_signal": label,
                    "second_signal_relative_order": condition, "pair_count": len(values),
                    "ivr_correct_pairs": sum(values), "ivr_correctness_rate": mean(values) if values else None,
                })
    summary = []
    for (budget, signal, condition), rows in group(observations, "budget", "second_signal",
                                                    "second_signal_relative_order").items():
        for omit in (None, *SEEDS):
            subset = [r for r in rows if r["seed"] != omit and r["pair_count"]]
            summary.append({
                "budget": budget, "second_signal": signal, "second_signal_relative_order": condition,
                "excluded_seed": omit, "informative_seeds": len(subset),
                "descriptive_pairs": sum(r["pair_count"] for r in subset),
                "ivr_correctness_equal_seed": mean(r["ivr_correctness_rate"] for r in subset) if subset else None,
            })
    return observations, summary


def stability_signals(history, ranks_by_state):
    states = index(table(V4 / "diagnostics/frozen_states.csv"), "source_method", "seed", "budget")
    arm_index = index(history, "study", "seed", "budget", "arm")
    trajectory = index(table(V5 / "phase1_analysis/kernel_drift.csv"), "seed", "budget", "stage")
    for row in ranks_by_state:
        if row["batch_signal"] != "Current-U IVR" or row["pair_sign_agreement"] is None:
            continue
        cohort, seed, budget = row["cohort"], str(row["seed"]), str(row["budget"])
        features = {}
        if cohort == "V4 IVR origin":
            archived = states[("gradient_ivr32", seed, budget)]
            verify(archived["checkpoint_sha256"] == arm_index[(cohort, seed, budget, "current_ivr")]["checkpoint_sha256"],
                   f"V4 stability state mismatch {seed} L{budget}")
            features = {f"current_vs_fixed_{k}": number(archived, k)
                        for k in ("singleton_spearman", "batch_overlap")}
        if cohort == "Prior V5 dynamics":
            point = trajectory[(seed, budget, "epoch_80")]
            features = {f"epoch80_to_replay_best_{k}": number(point, k)
                        for k in ("cka_to_best", "singleton_spearman_to_best", "overlap_to_best")}
        emit_signals({"target": "C", "cohort": cohort, "budget": row["budget"], "seed": row["seed"],
                      "benefit_left_nrmse": None, "outcome_agreement": row["pair_sign_agreement"]}, features)


def leave_one_unit(rows, analysis):
    out = []
    for (target, cohort, budget, signal), values in group(rows, "target", "cohort", "budget", "signal").items():
        key = "outcome_agreement" if target == "C" else "benefit_left_nrmse"
        seeds = {v["seed"] for v in values}
        verify(len(seeds) == len(values), f"More than one {signal} row per seed per stratum")
        for omit in (None, *sorted(seeds)):
            subset = [v for v in values if v["seed"] != omit]
            if not subset:
                continue
            x, y = [v["signal_value"] for v in subset], [v[key] for v in subset]
            out.append({
                "analysis": analysis, "target": target, "cohort": cohort, "budget": budget, "signal": signal,
                "excluded_seed": omit, "n_seeds": len(subset), "spearman": spearman(x, y),
                "mean_outcome": mean(y), "median_outcome": median(y), "distinct_feature_values": len(set(x)),
                "feature_positive_count": sum(v > 0 for v in x), "outcome_positive_count": sum(v > 0 for v in y),
                "status": ("descriptive_only" if len(x) >= 3 and len(set(x)) > 1 and len(set(y)) > 1
                           else "constant_or_insufficient_variation"),
            })
    return out


def rank_sensitivity(rows):
    stats = []
    for (cohort, budget, signal), values in group(rows, "cohort", "budget", "batch_signal").items():
        seeds = {r["seed"] for r in values}
        verify(len(seeds) == len(values), f"More than one rank row per seed per {cohort}:L{budget}:{signal}")
        for omit in (None, *sorted(seeds)):
            subset = [r for r in values if r["seed"] != omit]
            if not subset:
                continue
            rho = [r["rank_spearman"] for r in subset if r["rank_spearman"] is not None]
            agreement = [r["pair_sign_agreement"] for r in subset if r["pair_sign_agreement"] is not None]
            margins = [r["relative_margin_vs_pair_correctness_rho"] for r in subset
                       if r["relative_margin_vs_pair_correctness_rho"] is not None]
            stats.append({
                "cohort": cohort, "budget": budget, "batch_signal": signal, "excluded_seed": omit,
                "menu_states": len(subset), "seed_states_with_three_scored_nonconstant_arms": len(rho),
                "median_spearman": median(rho) if rho else None, "mean_spearman": mean(rho) if rho else None,
                "seed_states_with_comparable_pairs": len(agreement),
                "mean_equal_seed_pair_agreement": mean(agreement) if agreement else None,
                "seed_states_with_nonconstant_margin_association": len(margins),
                "median_relative_margin_vs_correctness_rho": median(margins) if margins else None,
                "descriptive_agree_pairs": sum(r["agree_pairs"] for r in subset),
                "descriptive_reverse_pairs": sum(r["reverse_pairs"] for r in subset),
                "descriptive_tie_pairs": sum(r["tie_pairs"] for r in subset),
            })
    return stats


def holdout_proxy_sign(paired):
    rows = []
    for _, panel in group(paired, "target", "cohort", "budget").items():
        for test in panel:
            others = [r for r in panel if r["seed"] != test["seed"]]
            fixed = sign(mean(r["benefit_left_nrmse"] for r in others))
            observed = test["left_wins"]
            advantage = test["proxy_relative_advantage_left"]
            proxy_choice = sign(advantage) if advantage is not None else None
            rows.append({
                **{key: test[key] for key in ("target", "cohort", "budget", "seed")},
                "held_out_true_direction": observed, "fixed_choice_from_other_seeds": fixed,
                "fixed_choice_correct": fixed == observed, "proxy_sign_choice": proxy_choice,
                "proxy_sign_correct": None if proxy_choice is None else proxy_choice == observed,
            })
    return rows


def write(output, name, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plot_pairs(output, paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    names = {
        ("A", "LLM-first", 333): "L333 · Current-U IVR vs Scientific PureLLM",
        ("A", "V4 common", 333): "L333 · Current-U IVR vs historical PureLLM",
        ("A", "Historical Stagewise", 525): "Historical L525 · IVR switch vs continue",
        ("B", "LLM-first", 333): "L333 · Numerical revision F vs self-revision E",
    }
    panels = group(paired, "target", "cohort", "budget")
    figure, axes = plt.subplots(2, 2, figsize=(12.2, 7.1), layout="constrained")
    for axis, (key, title) in zip(axes.flat, names.items()):
        points = panels[key]
        x = [row["proxy_relative_advantage_left"] for row in points]
        y = [row["benefit_left_nrmse"] for row in points]
        colors = ["#136a68" if v > 0 else "#b44739" for v in y]
        axis.scatter(x, y, c=colors, s=48, zorder=3)
        for estimate, benefit, row in zip(x, y, points):
            axis.annotate(str(row["seed"]), (estimate, benefit), xytext=(5, 5),
                          textcoords="offset points", fontsize=9)
        axis.axhline(0, color="#374453", lw=0.9)
        axis.grid(True, color="#dbe0e5", lw=0.7, alpha=0.8)
        axis.margins(x=0.17, y=0.19)
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.set_title(title, fontsize=11, loc="left")
        axis.set_xlabel("Relative IVR proxy advantage of first arm")
        axis.set_ylabel("Observed development NRMSE benefit")
    figure.savefig(output / "signal_proxy_reliability.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_task_e(output, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    full = {(row["budget"], row["batch_signal"]): row for row in summaries
            if row["cohort"] == "Task E formal" and row["excluded_seed"] is None}
    labels = ["Current-U IVR", "Ensemble IVR", "QBC", "Chemical coverage", "Latent coverage"]
    colors = ["#136a68", "#286797", "#a55614", "#8a4f91", "#636665"]
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), layout="constrained")
    for label, color in zip(labels, colors):
        rows = [full[(budget, label)] for budget in TASK_E_BUDGETS]
        for axis, key in zip(axes, ("mean_equal_seed_pair_agreement", "median_spearman")):
            axis.plot(range(3), [row[key] for row in rows], marker="o", lw=1.9, color=color, label=label)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].axhline(.5, color="#606d77", linestyle="--", lw=.8)
    axes[0].set_ylabel("Mean within-state pair agreement")
    axes[1].axhline(0, color="#606d77", linestyle="--", lw=.8)
    axes[1].set_ylabel("Median within-state Spearman ρ")
    for axis in axes:
        axis.set_xticks(range(3), [f"L{budget}" for budget in TASK_E_BUDGETS])
        axis.set_xlabel("Task E source budget")
        axis.grid(True, color="#dbe0e5", lw=.7, alpha=.8)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    figure.savefig(output / "signal_task_e_stages.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--verified-task-e-batches", type=Path,
                        help="Audited analyze_task_e.py batches.csv and sibling receipt.json "
                             "(defaults to task_e_results/batches.csv when present)")
    parser.add_argument("--plot", action="store_true", help="Render a static PNG with Matplotlib")
    args = parser.parse_args()
    history = table(EVIDENCE / "historical_batches.csv")
    bind_l525_batches(history)
    paired = pair_panels(history)
    e_path = args.verified_task_e_batches or (TASK_E if TASK_E.is_file() else None)
    e_archive = task_e_archive(e_path.resolve()) if e_path else {}
    ranked = rank_panels(history, e_archive)
    rank_summary = rank_sensitivity(ranked)
    stability_signals(history, ranked)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output, "signal_paired_states.csv", paired)
    write(args.output, "signal_predecision_values.csv", SIGNALS)
    write(args.output, "signal_univariate_loso.csv", leave_one_unit(SIGNALS, "full_sample_and_seed_deletion"))
    write(args.output, "signal_holdout_policy.csv", holdout_proxy_sign(paired))
    write(args.output, "signal_menu_directions.csv", ranked)
    write(args.output, "signal_menu_loso.csv", rank_summary)
    if e_archive:
        gates, gate_summary = task_e_proxy_qualification(e_archive)
        write(args.output, "signal_task_e_alignment.csv", gates)
        write(args.output, "signal_task_e_alignment_loso.csv", gate_summary)
    if args.plot:
        plot_pairs(args.output, paired)
        if e_archive:
            plot_task_e(args.output, rank_summary)
    (args.output / "signal_input_receipt.json").write_text(
        json.dumps({"inputs_sha256": INPUTS, "new_fits": 0, "remote_jobs": 0, "llm_calls": 0,
                    "sealed_test_label_reads": 0, "current_candidate_label_reads": 0}, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
