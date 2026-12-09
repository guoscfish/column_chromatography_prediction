"""Recompute descriptive same-state utility and finite-menu headroom from local shelves."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127.posterior import gaussian_epig_scores

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HISTORY = ROOT / "research/model_misspecification_scientific_al_20261207/results"
V2 = HERE.parent / "numerical_al_v2_20261127"
V3 = HERE.parent / "numerical_al_v3_long_horizon_20261129/reports/sealed_L1485"
V4 = HERE.parent / "numerical_al_v4_method_improvement_20261202"
DYNAMICS = ROOT / "research/numerical_al_v5_training_dynamics_20261208/results"
GROUP = ["study", "seed", "budget"]
A0 = {
    "Task C": "A", "Task D": "A", "LLM-first": "A", "Historical Stagewise": "handoff_ivr",
    "Scientific Stagewise": "switch", "V4 common": "current_ivr", "V4 IVR origin": "current_ivr",
    "Prior V5 dynamics": "replay_best_512", "Prior V5 guarded menu": "current_ivr",
}
IVR = "full_current_u_gain"
GAIN = "nrmse_gain"
ENDPOINTS = ("V1_rmse_gain_ml", "V2_rmse_gain_ml")


def finite_correlation(x, y, function):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(function(x, y).statistic)


def matrix_normal_epig_probe():
    features = np.random.default_rng(20261209).normal(size=(8, 3))
    factors = np.zeros((len(features), 2, 6))
    factors[:, 0, :3] = factors[:, 1, 3:] = features
    noise = .7 * np.eye(2)
    root = np.linalg.cholesky(np.array([[4, 1.2], [1.2, 1.5]]))
    original = gaussian_epig_scores(factors[:5], factors[3:], observation_noise=noise)
    changed = gaussian_epig_scores(root @ factors[:5], root @ factors[3:], observation_noise=root @ noise @ root.T)
    np.testing.assert_allclose(original, changed, rtol=1e-12, atol=1e-12)
    return {"max_absolute_difference": float(np.max(np.abs(original - changed))),
            "same_sorted_indices": bool(np.array_equal(np.argsort(-original), np.argsort(-changed)))}


def confirmed_identities(table):
    if table.duplicated(GROUP + ["arm"]).any():
        raise ValueError("duplicate source menu arm")
    for item in table.itertuples():
        if pd.isna(item.B32_ordered_ids):
            if not pd.isna(item.B32_ordered_hash):
                raise ValueError("selection hash without ordered batch")
            continue
        ids = json.loads(item.B32_ordered_ids)
        if len(ids) != 32 or len(set(ids)) != 32 or stable_hash(ids) != item.B32_ordered_hash:
            raise ValueError("mismatched historical B32 identities")


def transport_v4_cost(historical):
    raw = pd.read_csv(V4 / "results/per_round.csv", usecols=[
        "phase", "origin", "method", "seed", "budget", "main_fit_seconds", "combined_normalized_rmse",
        "outgoing_ids", "checkpoint_sha256", "fit_receipt_sha256",
    ])
    mapping = {
        "V4 common": {"origin": "common", "phase": ["A", "D"]},
        "V4 IVR origin": {"origin": "gradient_ivr32", "phase": ["B"]},
        "V4 Core-set origin": {"origin": "core_set32", "phase": ["B"]},
    }
    historical = historical.copy()
    for i, row in historical.iterrows():
        if row.study not in mapping:
            continue
        rule = mapping[row.study]
        base = raw.loc[raw.origin.eq(rule["origin"]) & raw.phase.isin(rule["phase"])
                       & raw.method.eq(row.arm) & raw.seed.eq(row.seed)]
        before, after = [base.loc[base.budget.eq(row.budget + delta)] for delta in (0, 32)]
        if len(before) != 1 or len(after) != 1:
            raise ValueError("V4 timing cannot be bound to the actual source and outcome")
        a, b = before.iloc[0], after.iloc[0]
        if (a.checkpoint_sha256 != row.checkpoint_sha256 or
            not np.isclose(b.combined_normalized_rmse, row.nrmse_after, rtol=0, atol=1e-12) or
            stable_hash(json.loads(a.outgoing_ids)) != row.B32_ordered_hash):
            raise ValueError("V4 timing receipt differs from the common-state row")
        historical.loc[i, "outcome_main_fit_s"] = b.main_fit_seconds
        historical.loc[i, "outcome_timing_receipt_sha256"] = b.fit_receipt_sha256
        next_round = (int(row.budget) - 333) // 32 + 1
        receipt_path = (V4 / "receipts/completed_v4" / f"phase_{b.phase}" / "rounds"
                        / f"{b.origin}-{row.arm}-{row.seed}" / f"round_{next_round:02d}/fit_receipt.json")
        receipt = json.loads(receipt_path.read_text())
        if (sha256_file(receipt_path) != b.fit_receipt_sha256 or receipt["fit"]["checkpoint_sha256"] != b.checkpoint_sha256
            or receipt["test_truth_access_count"] or receipt["active_labels"] != int(row.budget) + 32):
            raise ValueError("V4 fitted optimization state cannot be reproduced")
        historical.loc[i, "outcome_best_epoch"] = receipt["fit"]["best_epoch"]
        historical.loc[i, "outcome_epochs_run"] = receipt["fit"]["epochs_run"]
    return historical


def unique_menu(frame):
    picked = []
    used = {}
    for _, row in frame.iterrows():
        digest = row.get("B32_ordered_hash")
        if pd.notna(digest) and digest in used:
            other = used[digest]
            if not np.allclose([row[GAIN], *(row[x] for x in ENDPOINTS)],
                               [other[GAIN], *(other[x] for x in ENDPOINTS)], atol=1e-12, rtol=0):
                raise ValueError("Identical ordered batches have different outcomes inside one matched menu")
            continue
        picked.append(row)
        if pd.notna(digest):
            used[digest] = row
    return pd.DataFrame(picked)


def score_menus(table):
    summary, pairs = [], []
    for key, raw in table.groupby(GROUP, sort=False):
        tag = dict(zip(GROUP, key, strict=True))
        study, _, _ = key
        if raw.nrmse_before.nunique(dropna=True) > 1 or raw.checkpoint_sha256.nunique(dropna=True) > 1:
            raise ValueError(f"mixed source state {key}")
        frame = unique_menu(raw)
        valid = frame.loc[frame[IVR].notna()].reset_index(drop=True)
        values = valid[IVR].to_numpy()
        real = valid[GAIN].to_numpy()
        best = frame.loc[frame[GAIN].idxmax()]
        anchor = raw.loc[raw.arm.eq(A0.get(study))]
        baseline = anchor.iloc[0] if len(anchor) == 1 else None
        local_pairs = []
        for left, right in combinations(range(len(valid)), 2):
            diff_proxy, diff_real = values[left] - values[right], real[left] - real[right]
            tie = np.isclose(values[left], values[right], rtol=1e-8, atol=1e-10) or np.isclose(diff_real, 0, atol=1e-10)
            agreement = "tie" if tie else "concordant" if diff_proxy * diff_real > 0 else "discordant"
            local_pairs.append({**tag, "arm_left": valid.iloc[left].arm, "arm_right": valid.iloc[right].arm,
                                "absolute_proxy_gap": abs(diff_proxy),
                                "relative_proxy_gap": abs(diff_proxy) / max(abs(values[left]), abs(values[right]), 1e-30),
                                "absolute_nrmse_gap": abs(diff_real), "direction": agreement})
        pairs.extend(local_pairs)
        winner = real[np.isclose(values, values.max(), rtol=1e-8, atol=1e-10)].max() if len(real) else None
        result = {
            **tag, "archived_arm_count": len(raw), "nonduplicated_arm_count": len(frame), "proxy_scored_arms": len(valid),
            "known_ordered_batch_count": int(frame.B32_ordered_hash.notna().sum()),
            "ivr_spearman": finite_correlation(values, real, spearmanr),
            "ivr_kendall": finite_correlation(values, real, kendalltau),
            "best_menu_arm": best.arm, "best_menu_gain": best[GAIN],
            "a0_arm": None if baseline is None else baseline.arm,
            "a0_menu_headroom_nrmse": None if baseline is None else best[GAIN] - baseline[GAIN],
            "scored_menu_proxy_winner_regret_nrmse": None if winner is None else real.max() - winner,
            "all_menu_proxy_winner_regret_nrmse": None if winner is None else best[GAIN] - winner,
            "winner_endpoint_advantage_V1_ml": None if baseline is None else best[ENDPOINTS[0]] - baseline[ENDPOINTS[0]],
            "winner_endpoint_advantage_V2_ml": None if baseline is None else best[ENDPOINTS[1]] - baseline[ENDPOINTS[1]],
        }
        for state in ("concordant", "discordant", "tie"):
            result[state] = sum(pair["direction"] == state for pair in local_pairs)
        summary.append(result)
    return pd.DataFrame(summary), pd.DataFrame(pairs)


def read_prior_dynamics():
    path = DYNAMICS / "phase1_analysis/phase1_paired.csv"
    frame = pd.read_csv(path)
    data = pd.DataFrame({
        "study": "Prior V5 dynamics", "seed": frame.seed, "budget": frame.source_budget,
        "arm": frame.method, "checkpoint_sha256": None, "B32_ordered_hash": None, "B32_ordered_ids": None,
        "nrmse_before": frame.replay_start_combined_normalized_rmse,
        "nrmse_after": frame.candidate_combined_normalized_rmse,
        GAIN: frame.replay_start_combined_normalized_rmse - frame.candidate_combined_normalized_rmse,
        IVR: frame.matched_a0_proxy_gain, "outcome_main_fit_s": frame.training_seconds, "new_main_fits": frame.new_full_fits,
        **{f"V{i}_rmse_gain_ml": frame[f"replay_start_V{i}_rmse"] - frame[f"candidate_V{i}_rmse"] for i in (1, 2)},
    })
    if len(data) != 30:
        raise ValueError("incomplete prior-dynamics matched panel")
    return data


def broad_signals():
    source = V2 / "purellm_l333"
    table = pd.read_csv(source / "same_state_batches.csv")
    geometry = pd.read_csv(source / "strict_one_factor_selected_geometry.csv")
    for _, op in table.groupby("seed"):
        if (len(op) != 4 or op.ordered_ids_sha256.nunique() != 4 or
            any(op[k].nunique() != 1 for k in ("L_ids_hash", "U_ids_hash", "checkpoint_sha256", "validation_nrmse_before"))):
            raise ValueError("V2 historical panel does not bind one common state")
    for axis, rows in geometry.groupby("axis", sort=False):
        if len(rows) != len(table) or rows.duplicated(["seed", "method"]).any():
            raise ValueError("V2 single-factor geometry does not match the menu")
        table = table.merge(rows.set_index(["seed", "method"])[["batch_to_L_pairs", "batch_internal_pairs"]]
                            .rename(columns=lambda k: f"{axis}_{k}"),
                            on=["seed", "method"], validate="one_to_one")
    columns = ("mean_qbc_pool_percentile", "mean_main_prediction_magnitude", "latent_reference_coverage_gain_fraction",
               "fixed_reference_coverage_gain_fraction", "ensemble_ivr_relative_risk_reduction",
               "gradient_ivr_relative_risk_reduction", "emcm_mse_mean_norm",
               "EA_fraction_batch_to_L_pairs", "V/ul_batch_to_L_pairs")
    evidence = []
    for seed, frame in table.groupby("seed", sort=False):
        for col in columns:
            truth, score = frame.validation_nrmse_gain.to_numpy(), frame[col].to_numpy()
            evidence.append({"seed": seed, "cases": len(frame), "signal": col,
                             "spearman": finite_correlation(score, truth, spearmanr)})
    return table, pd.DataFrame(evidence)


def v3_longitudinal():
    key = ["method", "seed", "active_labels"]
    coverage = pd.read_csv(V3 / "mechanisms/round_coverage.csv")
    curves = pd.read_csv(V3 / "per_round.csv", usecols=[
        *key, "combined_normalized_rmse", "V1_rmse", "V2_rmse", "best_epoch", "epochs_run",
        "main_fit_seconds", "checkpoint_sha256", "fit_receipt_sha256",
    ])
    outcomes = curves.copy()
    outcomes["active_labels"] -= 32
    combined = coverage.merge(curves, on=key, validate="one_to_one").merge(
        outcomes, on=key, validate="one_to_one", how="left", suffixes=("_source", "_outcome"),
    )
    if len(combined) != len(coverage):
        raise ValueError("V3 trajectory geometry has an unbound source")
    for metric in ("combined_normalized_rmse", "V1_rmse", "V2_rmse"):
        combined[f"gain_{metric}"] = combined[f"{metric}_source"] - combined[f"{metric}_outcome"]
    if not np.allclose(combined.gain_combined_normalized_rmse, combined.observed_development_nrmse_gain,
                       atol=1e-12, rtol=0, equal_nan=True):
        raise ValueError("V3 reported next-row gain does not match the actual trajectory")
    combined["comparison_type"] = "separate_strategy_trajectory_not_same_state_counterfactual"
    conf = pd.read_csv(V3 / "mechanisms/ensemble_quality.csv")
    joint = combined.merge(conf, on=key, how="left", validate="one_to_one")
    joint["risk_reduction_fraction"] = (joint.initial_risk - joint.final_risk) / joint.initial_risk
    joint["phase"] = pd.cut(joint.active_labels, [333, 525, 813, 1005, 1485],
                            right=False, labels=["L333–525", "L525–813", "L813–1005", "L1005–1485"])
    scored = joint.loc[joint.observed_development_nrmse_gain.notna()]
    rows = []
    for (method, seed, phase), frame in scored.groupby(["method", "seed", "phase"], observed=True):
        for signal in ("risk_reduction_fraction", "chemical_mean_reduction_fraction",
                       "chemical_max_reduction_fraction", "latent_mean_reduction_fraction",
                       "latent_max_reduction_fraction", "new_molecules"):
            pairs = frame[[signal, "observed_development_nrmse_gain"]].dropna()
            if len(pairs) >= 3:
                rows.append({"method": method, "seed": seed, "phase": phase, "signal": signal, "rows": len(pairs),
                             "spearman": finite_correlation(pairs[signal].to_numpy(),
                                                            pairs.observed_development_nrmse_gain.to_numpy(),
                                                            spearmanr)})
    return joint, pd.DataFrame(rows)


def summarize(directory):
    started = time.perf_counter()
    source = HISTORY / "common_state_retrains.csv"
    historical = pd.read_csv(source)
    if not np.allclose(historical.nrmse_before - historical.nrmse_after, historical[GAIN], atol=1e-12, rtol=0):
        raise ValueError("source effects differ from raw paired accuracy")
    confirmed_identities(historical)
    historical = transport_v4_cost(historical)
    raw = pd.concat([historical, read_prior_dynamics()], ignore_index=True)
    menus, pairs = score_menus(raw)
    broad, broad_rank = broad_signals()
    trajectories, trajectory_rank = v3_longitudinal()
    condition_path = HISTORY / "common_state_conditions.csv"
    conditions = pd.read_csv(condition_path)
    check = conditions.merge(historical[GROUP + ["arm"]], on=GROUP + ["arm"], validate="many_to_one")
    if len(check) != len(conditions):
        raise ValueError("strict condition development rows are not bound to the historical states")
    supplemental = DYNAMICS / "followup_trial_analysis"
    guarded = pd.read_csv(supplemental / "frozen_arm_results.csv")
    guarded["paired_minus_current_ivr_nrmse"] = guarded.combined_normalized_rmse - guarded.groupby("seed")[
        "combined_normalized_rmse"
    ].transform(lambda s: s[guarded.choice.loc[s.index].eq("current_ivr")].item())
    guarded["finite_menu_regret_nrmse"] = guarded.combined_normalized_rmse - guarded.groupby("seed")[
        "combined_normalized_rmse"
    ].transform("min")
    if guarded.groupby("seed").size().ne(4).any():
        raise ValueError("Prior V5 guarded menu incomplete")

    directory.mkdir(parents=True, exist_ok=False)
    frames = {
        "historical_batches": raw, "within_menu": menus, "within_menu_pairs": pairs, "strict_development_effects": conditions,
        "v2_same_state_features": broad, "v2_signal_rank": broad_rank, "prior_guarded_menu": guarded,
        "prior_guarded_scenario_rank": pd.read_csv(supplemental / "scenario_rank_metrics.csv"),
        "v3_longitudinal_rounds": trajectories, "v3_longitudinal_phase_ranks": trajectory_rank,
    }
    for key, frame in frames.items():
        frame.to_csv(directory / f"{key}.csv", index=False)
    used = [
        source, condition_path, V4 / "results/per_round.csv", DYNAMICS / "phase1_analysis/phase1_paired.csv",
        V2 / "purellm_l333/same_state_batches.csv", V2 / "purellm_l333/strict_one_factor_selected_geometry.csv",
        supplemental / "frozen_arm_results.csv", supplemental / "scenario_rank_metrics.csv",
        V3 / "mechanisms/round_coverage.csv", V3 / "mechanisms/ensemble_quality.csv", V3 / "per_round.csv",
    ]
    (directory / "receipt.json").write_text(json.dumps({
        "source_sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in used},
        "files_sha256": {path.name: sha256_file(path) for path in sorted(directory.iterdir())},
        "script_sha256": sha256_file(Path(__file__)),
        "matrix_normal_epig_change_of_coordinates_probe": matrix_normal_epig_probe(),
        "source_groups_remain_separate": True, "method_pairs_are_independent_replicates": False,
        "official_test_targets_read": 0, "unrevealed_candidate_truth_read": 0, "new_main_fits": 0,
        "new_auxiliary_fits": 0, "wall_seconds": time.perf_counter() - started,
        "rows": {name: len(frame) for name, frame in frames.items()},
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    summarize(parser.parse_args().output)
