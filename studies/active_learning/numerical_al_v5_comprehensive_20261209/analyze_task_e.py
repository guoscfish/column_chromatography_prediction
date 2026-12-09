"""Analyze sealed common-state Task E fits using receipts only."""
from __future__ import annotations

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file

HERE = Path(__file__).resolve().parent
FROZEN = json.loads((HERE / "FROZEN_CONFIG.json").read_text())
PROTOCOL = json.loads((HERE / "TASK_E_MENU_PROTOCOL.json").read_text())
A0 = "current_ivr"
POINT_METRIC = "combined_normalized_rmse"
GAIN_NAMES = ("combined", "V1", "V2")
AXES = {"EA_fraction": "ea", "V/ul": "sample_volume"}
TIE_TOLERANCE = 1e-12


def read(path):
    return json.loads(path.read_text())


def check(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"Broken Task E artifact seal at {path}")
    return path


def verify_files(directory, files):
    for name, digest in files.items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Invalid file location in receipt from {directory}")
        check(path, digest)


def collect(shards, include_complete_states=False):
    runs, menus_seen, results_seen = [], set(), set()
    batches, conditions, menus = [], [], []
    for shard in shards:
        contract_path, cohort_path = shard / "run_contract.json", shard / "pre_reveal_cohort.json"
        contract, cohort = read(contract_path), read(cohort_path)
        contract_sha = sha256_file(contract_path)
        cohort_sha = sha256_file(cohort_path)
        current_protocol = sha256_file(HERE / "TASK_E_MENU_PROTOCOL.json")
        current_frozen = sha256_file(HERE / "FROZEN_CONFIG.json")
        expected = {f"{seed}:{budget}" for seed in contract["seeds"] for budget in contract["budgets"]}
        if (not expected or not set(contract["seeds"]) <= set(FROZEN["seeds"])
            or not set(contract["budgets"]) <= set(FROZEN["utility"]["common_budgets"])
            or len(expected) * PROTOCOL["menu_size"] != contract["main_fits_cap"]
            or contract["new_paid_llm_calls"] or contract["sealed_test_label_access_count"]
            or contract["protocol_sha256"] != current_protocol or contract["frozen_comprehensive_sha256"] != current_frozen
            or cohort["contract_sha256"] != contract_sha or set(cohort["menus"]) != expected):
            raise ValueError(f"Invalid Task E method, rights or cohort declaration at {shard}")
        if prior := expected & menus_seen:
            raise ValueError(f"Independent shard inputs overlap at {sorted(prior)}")
        menus_seen.update(expected)
        terminal_path = shard / "run_completion.json"
        terminal = read(terminal_path) if terminal_path.is_file() else None
        if terminal is None and not include_complete_states:
            raise FileNotFoundError(f"No completed Task E shard receipt at {terminal_path}")
        if terminal and (terminal["run_contract_sha256"] != contract_sha or terminal["pre_reveal_cohort_sha256"] != cohort_sha
                         or set(terminal["completed_menu_receipts"]) != expected
                         or terminal["main_fits"] != contract["main_fits_cap"]
                         or terminal["sealed_test_label_access_count"] or terminal["new_llm_calls"]):
            raise ValueError(f"Invalid Task E terminal receipt at {shard}")
        verified = {}
        for key, menu_sha in cohort["menus"].items():
            seed, budget = map(int, key.split(":"))
            root = shard / f"seed_{seed}" / f"L{budget}"
            menu = read(check(root / "menu.json", menu_sha))
            _verify_menu(root, menu, seed, budget)
            complete_path = root / "complete.json"
            if terminal:
                check(complete_path, terminal["completed_menu_receipts"][key])
            elif not complete_path.is_file():
                continue
            complete = read(complete_path)
            if (complete["seed"] != seed or complete["source_budget"] != budget
                or complete["completed_refits"] != PROTOCOL["menu_size"] or set(complete["arm_files"]) != set(menu["menu"])
                or complete["sealed_test_label_access_count"]):
                raise ValueError(f"Invalid complete state seal at {root}")
            check(root / "source_validation_predictions.npy", complete["source_validation_predictions_sha256"])
            verified[key] = sha256_file(complete_path)
            results_seen.add(key)
            before = None
            for arm, digest in complete["arm_files"].items():
                entry = menu["menu"][arm]
                result = _verified_arm(root / arm, digest, arm, entry, seed, budget, cohort_sha, menu_sha)
                if before is not None and result["formal_before"] != before:
                    raise ValueError(f"Before-state development metrics differ within {root}")
                before = result["formal_before"]
                batches.append(_batch_row(seed, budget, arm, entry, menu, result, contract, menu_sha))
                conditions.extend({"seed": seed, "budget": budget, "arm": arm, **row}
                                  for row in result["condition_response"])
            menus.append({"seed": seed, "budget": budget, "menu_sha256": menu_sha,
                          "complete_sha256": verified[key], "new_fits": PROTOCOL["menu_size"],
                          "qualified_gpu_uuid": contract["hardware"]["gpu_uuid"],
                          "menu_wall_seconds": menu["design_audit"]["menu_wall_seconds"],
                          "ensemble_effective_rank": menu["design_audit"]["committee"]["effective_rank"],
                          "skipped_designs": json.dumps(menu["design_audit"]["skipped_or_duplicated_designs"], sort_keys=True)})
        runs.append({"run": str(shard), "run_contract_sha256": contract_sha, "pre_reveal_cohort_sha256": cohort_sha,
                     "run_completion_sha256": sha256_file(terminal_path) if terminal else None,
                     "worker_code_sha256": contract["worker_code_sha256"], "menu_code_sha256": contract["menu_code_sha256"],
                     "verified_complete_states": verified, "declared_states": sorted(expected)})
    all_states = {f"{s}:{b}" for s in FROZEN["seeds"] for b in FROZEN["utility"]["common_budgets"]}
    if not batches:
        raise ValueError("No sealed, complete twelve-arm states to analyze")
    if len({run["menu_code_sha256"] for run in runs}) != 1:
        raise ValueError("Do not aggregate Task E shards produced by different menu code versions")
    return pd.DataFrame(batches), pd.DataFrame(conditions), pd.DataFrame(menus), runs, sorted(all_states - results_seen)


def _verify_menu(root, menu, seed, budget):
    entries = menu["menu"]
    if (menu["source"]["seed"] != seed or menu["source"]["budget"] != budget
        or menu["current_U_truth_access_count"] or menu["development_truth_used_for_acquisition"]
        or menu["sealed_test_label_access_count"] or len(entries) != PROTOCOL["menu_size"] or A0 not in entries):
        raise ValueError(f"Invalid Task E menu rights, coordinates or size at {root}")
    sets = set()
    for arm, entry in entries.items():
        n = PROTOCOL["batch_size"]
        if (Path(arm).name != arm or len(entry["ids"]) != n or len(set(entry["ids"])) != n
            or len(entry["positions"]) != n or len(set(entry["positions"])) != n
            or len(entry["canonical_indices"]) != n or len(set(entry["canonical_indices"])) != n
            or entry["ordered_ids_sha256"] != stable_hash(entry["ids"])
            or entry["set_sha256"] != stable_hash(sorted(entry["ids"])) or entry["set_sha256"] in sets):
            raise ValueError(f"Duplicate or invalid Task E batch at {root}/{arm}")
        sets.add(entry["set_sha256"])
    verify_files(root, menu["files"])


def _verified_arm(root, digest, arm, entry, seed, budget, cohort_sha, menu_sha):
    result = read(check(root / "result.json", digest))
    if (result["arm"] != arm or result["seed"] != seed or result["source_budget"] != budget
        or result["menu_sha256"] != menu_sha or result["selected_ids_sha256"] != entry["ordered_ids_sha256"]
        or result["member"] != 0 or result["new_refits"] != 1 or result["sealed_test_label_access_count"]):
        raise ValueError(f"Counterfactual fit has invalid state or test rights at {root}")
    for key, result_field in (("fit/best.pt", "outcome_checkpoint_sha256"),
                              ("validation_predictions.npy", "validation_predictions_sha256")):
        if result["files"][key] != result[result_field]:
            raise ValueError(f"Inconsistent Task E outcome file declaration at {root}")
    verify_files(root, result["files"])
    reveal = read(check(root / "reveal.json", result["files"]["reveal.json"]))
    access = reveal["access"]
    if (reveal["cohort_sha256"] != cohort_sha or reveal["menu_sha256"] != menu_sha
        or reveal["selected_ids_sha256"] != entry["ordered_ids_sha256"] or reveal["sealed_test_label_access_count"]
        or access["purpose"] != "after_acquisition_fit" or access["requested_rows"] != PROTOCOL["batch_size"]
        or access["requested_ids_hash"] != ids_hash(entry["ids"]) or access["roles"] != "u0"
        or not access["acquisitions_frozen"]):
        raise ValueError(f"Counterfactual reveal was not bound to the correct cohort at {root}")
    before, after = result["formal_before"], result["formal_after"]
    if (not before["all_outputs_finite"] or not after["all_outputs_finite"]
        or not np.isclose(before[POINT_METRIC] - after[POINT_METRIC], result["formal_nrmse_gain"], atol=1e-12, rtol=0)):
        raise ValueError(f"Development score does not reproduce from sealed metrics at {root}")
    return result


def _batch_row(seed, budget, arm, entry, menu, result, contract, menu_sha):
    before, after = result["formal_before"], result["formal_after"]
    initial_ivr = menu["menu"][A0]["full_current_u_gain"]
    row = {"seed": seed, "budget": budget, "arm": arm, "menu_sha256": menu_sha,
           "batch_set_sha256": entry["set_sha256"], "trained_checkpoint_sha256": result["outcome_checkpoint_sha256"],
           "hardware_uuid": contract["hardware"]["gpu_uuid"], "current_ivr": entry["full_current_u_gain"],
           "ivr_ratio_to_A0": entry["full_current_u_gain"] / initial_ivr,
           "ensemble_ivr": entry["ensemble_relative_gain"], "qbc": entry["qbc_mean"],
           "gain_combined": result["formal_nrmse_gain"], "before_combined": before[POINT_METRIC],
           "after_combined": after[POINT_METRIC], "training_seconds": result["training_seconds"],
           "best_epoch": result["best_epoch"], "epochs_run": result["epochs_run"],
           "ensemble_effective_rank": menu["design_audit"]["committee"]["effective_rank"],
           "n_seed_noise_repeats": 0}
    for label in ("latent", "chemical"):
        for statistic, value in entry[f"{label}_coverage_gain"].items():
            row[f"{label}_{statistic}"] = value
    for values in entry["one_factor_pairs"]:
        prefix = AXES.get(values["axis"], values["axis"])
        row.update({f"{prefix}_{key}": val for key, val in values.items() if key != "axis"})
        row[f"{prefix}_pairs"] = values["batch_to_L_pairs"] + values["batch_internal_pairs"]
    for i, endpoint in enumerate(GAIN_NAMES[1:]):
        for metric in ("rmse", "mae", "r2"):
            field = f"{endpoint}_{metric}"
            row.update({f"before_{field}": before[field], f"after_{field}": after[field],
                        f"gain_{field}": (after[field] - before[field]) if metric == "r2" else (before[field] - after[field])})
        row[f"gain_{endpoint}"] = row[f"gain_{endpoint}_rmse"] / menu["source"]["target_scales"][i]
        for quantile, values in zip(("q10", "q50", "q90"), entry["main_q50_endpoint_quantiles_ml"]):
            row[f"predictor_q50_{endpoint}_{quantile}_ml"] = values[i]
    return row


def _sign(value):
    return 0 if abs(value) <= TIE_TOLERANCE else int(np.sign(value))


def uncertainty(values):
    """Equal seed weighting, then the exact ordinary resampling distribution for at most five seeds."""
    sample = np.asarray(values, dtype=float)
    sample = sample[np.isfinite(sample)]
    bounds = (None, None)
    if len(sample) >= 3:
        positions = np.asarray(list(product(range(len(sample)), repeat=len(sample))))
        bounds = np.quantile(sample[positions].mean(axis=1), [.025, .975]).tolist()
    return {"n_seeds": len(sample), "mean": float(sample.mean()) if len(sample) else None,
            "median": float(np.median(sample)) if len(sample) else None,
            "seed_sd": float(sample.std(ddof=1)) if len(sample) > 1 else None,
            "seed_bootstrap_p025": bounds[0], "seed_bootstrap_p975": bounds[1]}


def contrasts(batches):
    signals = ["current_ivr", "ensemble_ivr", "qbc", "latent_mean", "latent_max", "chemical_mean", "chemical_max",
               *sorted(c for c in batches.columns if c.endswith("_pairs")),
               *sorted(c for c in batches.columns if c.startswith("predictor_q50_"))]
    ranks, matched, headroom, controls = [], [], [], []
    for (seed, budget), frame in batches.groupby(["seed", "budget"], sort=True):
        state = {"seed": seed, "budget": budget}
        reference = frame.set_index("arm").loc[A0]
        for endpoint in GAIN_NAMES:
            gain = f"gain_{endpoint}"
            y = frame[gain].to_numpy()
            best = frame.iloc[int(np.argmax(y))]
            headroom.append({**state, "endpoint": endpoint, "n_arms": len(frame),
                             "best_empirical_menu_arm": best.arm, "A0_gain": reference[gain], "best_gain": best[gain],
                             "finite_menu_headroom": float(best[gain] - reference[gain]),
                             "best_vs_A0_training_seconds": best.training_seconds - reference.training_seconds})
            for _, row in frame.iterrows():
                diff = float(row[gain] - reference[gain])
                controls.append({**state, "arm": row.arm, "endpoint": endpoint, "gain_advantage_vs_A0": diff,
                                 "win_vs_A0": _sign(diff) == 1, "tie_vs_A0": _sign(diff) == 0})
            for feature in signals:
                x = frame[feature].to_numpy()
                valid = np.isfinite(x) & np.isfinite(y)
                x, target = x[valid], y[valid]
                n = len(x)
                rows = [(_sign(x[i] - x[j]), _sign(target[i] - target[j])) for i, j in combinations(range(n), 2)]
                directions = [(p, a) for p, a in rows if p and a]
                agreeing = sum(p == a for p, a in directions)
                rho = spearmanr(x, target).statistic if n > 2 and np.ptp(x) > TIE_TOLERANCE and np.ptp(target) > TIE_TOLERANCE else None
                ranks.append({**state, "endpoint": endpoint, "signal": feature, "n_arms": n,
                              "spearman": rho, "pairs_total": len(rows), "pairs_comparable": len(directions),
                              "pairs_agree": agreeing, "pair_sign_agreement": agreeing / len(directions) if directions else None,
                              "proxy_tied_pairs": sum(p == 0 for p, _ in rows), "actual_tied_pairs": sum(a == 0 for _, a in rows)})
        for (_, left), (_, right) in combinations(frame.iterrows(), 2):
            gap = abs(left.current_ivr - right.current_ivr) / max(abs(left.current_ivr), abs(right.current_ivr), 1e-30)
            threshold = 1 - PROTOCOL["near_iv_ratio_fallback_floor"]
            if gap > threshold + TIE_TOLERANCE:
                continue
            matched.append({**state, "left_arm": left.arm, "right_arm": right.arm, "relative_ivr_gap": gap,
                            "strict_within_one_percent": gap <= 1 - PROTOCOL["near_iv_ratio_floor"] + TIE_TOLERANCE,
                            "involves_A0": A0 in (left.arm, right.arm),
                            "is_designed_matched_vs_A0": (A0 == left.arm and right.arm.startswith("value_matched_"))
                                                        or (A0 == right.arm and left.arm.startswith("value_matched_")),
                            "absolute_latent_gain_gap": abs(left.latent_mean - right.latent_mean),
                            "absolute_chemical_gain_gap": abs(left.chemical_mean - right.chemical_mean),
                            **{f"absolute_gain_gap_{e}": abs(left[f"gain_{e}"] - right[f"gain_{e}"]) for e in GAIN_NAMES}})
    return map(pd.DataFrame, (ranks, matched, headroom, controls))


def summarize(frame, keys, metrics):
    records = []
    if frame.empty:
        return pd.DataFrame(columns=[*keys, "metric", *uncertainty([])])
    for grouping in (["budget", *keys], keys):
        for group, rows in frame.groupby(grouping):
            if not isinstance(group, tuple):
                group = (group,)
            base = dict(zip(grouping, group))
            base.setdefault("budget", "all_equal_seed_weight")
            for metric in metrics:
                # No pair or same-seed state is counted as an independent replication.
                by_seed = rows.groupby("seed")[metric].mean()
                records.append({**base, "metric": metric, "n_rows": len(rows), **uncertainty(by_seed)})
    return pd.DataFrame(records)


def analyze(shards, output, include_complete_states=False):
    batches, conditions, menus, runs, pending = collect(shards, include_complete_states)
    ranks, matched, headroom, controls = contrasts(batches)
    if not matched.empty:
        matched["match_class"] = np.where(matched["strict_within_one_percent"], "0–1%", "1–3%")
    tables = {"batches": batches, "condition_response": conditions, "menus": menus,
              "proxy_diagnostics": ranks, "ivr_matched_pairs": matched, "finite_headroom": headroom,
              "paired_controls": controls,
              "proxy_summary": summarize(ranks, ["endpoint", "signal"], ["spearman", "pair_sign_agreement"]),
              "matched_summary": summarize(matched, ["match_class"], [f"absolute_gain_gap_{e}" for e in GAIN_NAMES]),
              "headroom_summary": summarize(headroom, ["endpoint"], ["finite_menu_headroom"]),
              "control_summary": summarize(controls, ["arm", "endpoint"], ["gain_advantage_vs_A0", "win_vs_A0", "tie_vs_A0"])}
    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, table in tables.items():
        path = output / f"{name}.csv"
        table.to_csv(path, index=False)
        hashes[path.name] = {"rows": len(table), "sha256": sha256_file(path)}
    receipt = {"analysis_sha256": sha256_file(Path(__file__)), "shards": runs, "outputs": hashes,
               "states_complete": len(menus), "required_states_excluded_or_pending": pending,
               "counterfactual_fits": len(batches), "additional_training_repeats": 0,
               "train_noise_status": "not identified; all primary fits use member 0 with no independent training RNG repeat",
               "intervals": "equal-weight seed bootstrap, exact resampling distribution, withheld for fewer than three informative seeds",
               "pair_sign_denominator": f"within-state pairs with neither proxy nor actual difference tied at absolute {TIE_TOLERANCE:g}",
               "new_fits": 0, "new_label_access_count": 0, "new_paid_llm_calls": 0, "sealed_test_label_access_count": 0}
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--include-complete-states", action="store_true",
                        help="Allow sealed complete 12-arm states from nonterminal shards and report all omitted states")
    args = parser.parse_args()
    if any(args.output.resolve().is_relative_to(shard.resolve()) for shard in args.shard):
        parser.error("Keep the analysis path outside all immutable Task E shard roots")
    analyze(args.shard, args.output, args.include_complete_states)
