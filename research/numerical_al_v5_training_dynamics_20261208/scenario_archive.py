"""Score three archived B32 arms using legal grouped inner risk and paired residual scenarios."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import kendalltau, spearmanr

from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, ids_hash, stable_hash

from .online_teacher import COLUMNS, design_matrix, molecule_folds, ridge_coefficients, ridge_factor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CANONICAL = ROOT / "experiments/e0_4g_baseline/canonical_4g.csv"
V4 = ROOT / "studies/active_learning/numerical_al_v4_method_improvement_20261202/receipts/completed_v4"
SPLIT = ROOT / "studies/active_learning/qgeognn_v2_row_sequential_b32/splits"
STUDY = HERE / "results"
FEEDBACK = STUDY / "prequential/feedback.csv"
PHASE1 = STUDY / "phase1_fast_DaCCU6"
A0 = "replay_best_512"
ARMS = (A0, "trajectory_kernel", "trajectory_marginal")
METRIC = "combined_normalized_rmse"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write_new(path, payload):
    with path.open("x") as output:
        json.dump(payload, output, indent=2)
        output.write("\n")


def old_support(seed, seed_feedback, partition):
    l0 = partition[partition.role.eq("l0")].sample_id.tolist()
    u0 = partition[partition.role.eq("u0")].sample_id.tolist()
    store = RestrictedLabelStore(CANONICAL, partition)
    y = [store.reveal(l0, "initial_fit")]
    chronology = [-1] * len(l0)
    known, current_pool, ancestry = list(l0), set(u0), []
    for round_idx in range(6):
        prior_budget = 333 + 32 * round_idx
        leaf = V4 / f"phase_A/rounds/common-current_ivr-{seed}/round_{round_idx:02d}"
        selection_path, reveal_path = (leaf / f"{kind}_receipt.json" for kind in ("selection", "reveal"))
        selection, reveal = read(selection_path), read(reveal_path)
        selected = selection["outgoing_ids"]
        listed = seed_feedback[seed_feedback.preselection_budget.eq(prior_budget)].sample_id.tolist()
        if (
            len(set(selected)) != 32 or listed != selected or not set(selected) <= current_pool
            or reveal["selection_receipt_sha256"] != sha(selection_path)
            or reveal["selected_ids_ordered_hash"] != stable_hash(selected)
            or reveal["label_access"]["requested_ids_hash"] != ids_hash(selected)
            or not reveal["label_access"]["acquisitions_frozen"]
            or reveal["test_truth_access_count"]
        ):
            raise ValueError("Historical N0 reveal receipt or feedback identity mismatch")
        store.freeze_acquisitions(selected)
        y.append(store.reveal(selected, "after_acquisition_fit"))
        chronology.extend([round_idx] * 32)
        known.extend(selected)
        current_pool.difference_update(selected)
        ancestry.append({"prior_budget": prior_budget, "selection_sha256": sha(selection_path),
                         "reveal_sha256": sha(reveal_path), "ordered_ids_sha256": stable_hash(selected)})
    if len(known) != 525 or len(current_pool) != 2805:
        raise ValueError("Expected the own-N0 L525 partition")
    return known, [item for item in u0 if item in current_pool], np.vstack(y), np.array(chronology), ancestry


def read_menu(cell, known, pool):
    path = cell / "sealed_menu.json"
    menu = read(path)
    menu_sha = sha(path)
    if (
        menu["ordered_L_sha256"] != stable_hash(known) or menu["ordered_U_sha256"] != stable_hash(pool)
        or menu["test_truth_access_count"] or menu["new_candidate_label_access_count"]
    ):
        raise ValueError("Menu and historical L/U do not agree")
    candidates = {}
    for arm in ARMS:
        selection_path = cell / f"selection_{arm}.csv"
        with selection_path.open() as stream:
            actual = [row["sample_id"] for row in csv.DictReader(stream)]
        sealed = menu["selected"][arm]
        if (len(set(actual)) != 32 or actual != sealed["ids"] or sha(selection_path) != sealed["csv_sha256"]
                or [pool[pos] for pos in sealed["positions"]] != actual):
            raise ValueError("Ordered B32 differs from menu")
        candidates[arm] = actual
    if len({stable_hash(rows) for rows in candidates.values()}) != len(ARMS):
        raise ValueError("Repeated B32 in the three-arm menu")
    return candidates, menu_sha


def rolling_residuals(x, truth, rounds, training):
    residuals = []
    for round_index in range(6):
        previous = training[rounds[training] < round_index]
        chosen = training[rounds[training] == round_index]
        if len(chosen):
            prediction = x[chosen] @ ridge_coefficients(x[previous], truth[previous])
            residuals.append(truth[chosen] - prediction)
    return np.vstack(residuals)


def expected_gains(transfer, original_error, donors, scale):
    # Rows receive independent joint V1/V2 residual draws from the empirical donor distribution.
    # The endpoint-diagonal combined squared loss only uses covariance's marginal variances.
    residual_mean = donors.mean(axis=0)
    residual_variance = donors.var(axis=0)
    mean_update = transfer.sum(axis=1)[:, None] * residual_mean
    penalty = (transfer**2).sum(axis=1)[:, None] * residual_variance
    gain = (2 * original_error * mean_update - mean_update**2 - penalty) / scale**2
    centered_gain = -penalty / scale**2
    return float(gain.mean()), float(centered_gain.mean())


def evaluate_menu_inner(seed, features, known, y, rounds, candidates):
    l_features = features.loc[known]
    x = design_matrix(l_features)
    menus = {arm: design_matrix(features.loc[ids]) for arm, ids in candidates.items()}
    grouped = molecule_folds(l_features, seed)
    molecules = l_features.canonical_smiles.to_numpy()
    fold_rows, summaries, fold_audits = [], [], []
    for fold, (training, held) in enumerate(grouped):
        if set(molecules[training]) & set(molecules[held]):
            raise ValueError("Molecule leak in inner fold")
        current_factor = ridge_factor(x[training])
        weights = ridge_coefficients(x[training], y[training], current_factor)
        scale = y[training[rounds[training] < 0]].std(axis=0)
        if np.any(scale <= 0):
            raise ValueError("Degenerate endpoint scale in inner training support")
        donors = rolling_residuals(x, y, rounds, training)
        x_target = x[held]
        error = y[held] - x_target @ weights
        fold_audits.append({
            "fold": fold, "inner_train_rows": len(training), "inner_held_rows": len(held),
            "inner_held_molecules": len(set(molecules[held])), "donor_rows": len(donors),
            "donor_endpoint_corr": float(np.corrcoef(donors.T)[0, 1]),
            "donor_bias_ml": donors.mean(axis=0).tolist(),
            "inner_train_ids_sha256": stable_hash(l_features.index[training].tolist()),
            "inner_held_ids_sha256": stable_hash(l_features.index[held].tolist()),
        })
        for arm, batch in menus.items():
            pbt = cho_solve(current_factor, batch.T)
            innovation = cho_factor(np.eye(len(batch)) + batch @ pbt, lower=True)
            cross = x_target @ pbt
            transfer = cho_solve(innovation, cross.T).T
            given = expected_gains(transfer, error, donors, scale)
            ivr = np.mean(np.einsum("ij,ij->i", cross, transfer))
            # Direct solve for one hypothetical paired draw catches inverse direction/ordering errors.
            scenario = donors[np.random.default_rng(seed + 8191 * fold).integers(len(donors), size=len(batch))]
            candidates_y = batch @ weights + scenario
            weights_next = ridge_coefficients(np.vstack((x[training], batch)), np.vstack((y[training], candidates_y)))
            if not np.allclose(x_target @ (weights_next - weights), transfer @ scenario, atol=1e-9, rtol=1e-8):
                raise FloatingPointError("Rank-32 update disagrees with directly refitted ridge")
            fold_rows.append({"seed": seed, "fold": fold, "arm": arm, "held_rows": len(held),
                              "paired_scenario_gain": given[0], "centered_scenario_gain": given[1],
                              "same_feature_ivr": ivr,
                              "held_baseline_mse": float(np.mean((error / scale)**2))})
    fold_data = pd.DataFrame(fold_rows)
    for arm, arm_rows in fold_data.groupby("arm"):
        row = {"seed": seed, "arm": arm}
        for metric in ("paired_scenario_gain", "centered_scenario_gain", "same_feature_ivr", "held_baseline_mse"):
            row[metric] = float(np.average(arm_rows[metric], weights=arm_rows.held_rows))
        summaries.append(row)
    return summaries, fold_rows, fold_audits


def score(output):
    started = perf_counter()
    config = read(output / "config.json")
    if (output / "score_manifest.json").exists():
        raise FileExistsError("Score manifest is already sealed")
    feedback = pd.read_csv(FEEDBACK, usecols=["seed", "sample_id", "preselection_budget"])
    features = pd.read_csv(CANONICAL, usecols=["sample_id", *COLUMNS]).set_index("sample_id")
    score_rows, folds, audit = [], [], []
    for seed in config["seed_order"]:
        partition = pd.read_csv(SPLIT / f"row_seed_{seed}.csv", usecols=["sample_id", "role"])
        known, pool, truth, timepoints, history = old_support(seed, feedback[feedback.seed.eq(seed)], partition)
        candidates, menu_sha = read_menu(PHASE1 / f"seed_{seed}/L525", known, pool)
        if set(known).intersection(set.union(*(set(ids) for ids in candidates.values()))):
            raise ValueError("Hypothetical candidate already labeled")
        rows, fold_stats, audit_fold = evaluate_menu_inner(seed, features, known, truth, timepoints, candidates)
        score_rows.extend({**r, "ordered_B32_sha256": stable_hash(candidates[r["arm"]]), "menu_sha256": menu_sha} for r in rows)
        folds.extend(fold_stats)
        audit.append({"seed": seed, "six_prior_observations": history, "folds": audit_fold,
                      "current_L_rows": len(known), "current_U_rows": len(pool),
                      "remaining_pool_molecules": int(features.loc[pool].canonical_smiles.nunique()),
                      "labeled_molecules": int(features.loc[known].canonical_smiles.nunique()),
                      "pool_rows_from_labeled_molecules_fraction": float(features.loc[pool].canonical_smiles.isin(features.loc[known].canonical_smiles).mean())})
    files = {"scores.csv": score_rows, "per_fold.csv": folds}
    for name, data in files.items():
        pd.DataFrame(data).to_csv(output / name, index=False, mode="x")
    write_new(output / "score_manifest.json", {
        "config_sha256": sha(output / "config.json"), "feedback_identity_source_sha256": sha(FEEDBACK),
        "teacher_sha256": sha(HERE / "online_teacher.py"), "sealed_scores_sha256": {p: sha(output / p) for p in files},
        "stage": "sealed prior to reading evaluation outcomes", "seed_audit": audit,
        "candidate_truth_reads": 0, "development_truth_reads": 0, "test_truth_reads": 0,
        "new_neural_fits": 0, "wall_seconds": perf_counter() - started,
    })


def evaluation_summary(scores, fields):
    rows = []
    for seed, menu in scores.groupby("seed"):
        best = menu.sort_values(["cold_nrmse", "arm"]).iloc[0]
        for field in fields:
            order = menu.sort_values([field, "arm"], ascending=[False, True]) if field != "A0" else menu[menu.arm.eq(A0)]
            choice = order.iloc[0]
            rho = float(spearmanr(menu[field], -menu.cold_nrmse).statistic) if field != "A0" else None
            tau = float(kendalltau(menu[field], -menu.cold_nrmse).statistic) if field != "A0" else None
            rows.append({
                "seed": seed, "scorer": field, "preferred": choice.arm, "oracle_best": best.arm,
                "top_hit": choice.arm == best.arm, "spearman": rho, "kendall": tau,
                "observed_regret_nrmse": choice.cold_nrmse - best.cold_nrmse,
            })
    return pd.DataFrame(rows)


def evaluate(output):
    started = perf_counter()
    config, manifest = read(output / "config.json"), read(output / "score_manifest.json")
    if manifest["config_sha256"] != sha(output / "config.json") or sha(output / "scores.csv") != manifest["sealed_scores_sha256"]["scores.csv"]:
        raise ValueError("Scoring inputs or seal were modified")
    scores = pd.read_csv(output / "scores.csv")
    outcomes, outcome_hashes = [], {}
    for row in scores.itertuples():
        cell = PHASE1 / f"seed_{row.seed}/L525"
        menu_path = cell / "sealed_menu.json"
        if (sha(menu_path) != row.menu_sha256 or read(cell / "complete.json")["sealed_menu_sha256"] != row.menu_sha256
                or stable_hash(read(menu_path)["selected"][row.arm]["ids"]) != row.ordered_B32_sha256):
            raise ValueError("Sealed score is unbound from completed refit menu")
        outcome_path = cell / row.arm / "result.json"
        result = read(outcome_path)
        if (result["seed"], result["source_budget"], result["method"]) != (row.seed, 525, row.arm):
            raise ValueError("Archived evaluation outcome identity mismatch")
        outcomes.append(result["candidate"][METRIC])
        outcome_hashes[str(outcome_path.relative_to(HERE))] = sha(outcome_path)
    scores["cold_nrmse"] = outcomes
    fields = ["paired_scenario_gain", "centered_scenario_gain", "same_feature_ivr", "A0"]
    compared = evaluation_summary(scores, fields)
    groups = []
    for cohort, rows in (("all", compared), ("independent", compared[compared.seed.ne(config["development_seed"])])):
        stats = rows.groupby("scorer")[["top_hit", "spearman", "kendall", "observed_regret_nrmse"]].agg({
            "top_hit": "sum", "spearman": "median", "kendall": "median", "observed_regret_nrmse": "mean",
        }).reset_index()
        stats["cohort"] = cohort
        stats["seeds"] = rows.seed.nunique()
        groups.append(stats)
    cohort_data = pd.concat(groups)
    for name, frame in (("score_vs_cold.csv", scores), ("per_seed_regret.csv", compared), ("cohort_summary.csv", cohort_data)):
        frame.to_csv(output / name, index=False, mode="x")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for seed, subset in scores.groupby("seed"):
        axes[0].scatter(subset.paired_scenario_gain, -subset.cold_nrmse, s=22, label=str(seed))
    axes[0].set(xlabel="Scenario expected held-L squared risk gain", ylabel="Negative cold-start NRMSE")
    axes[0].legend(title="Seed", frameon=False, ncol=2, fontsize=8)
    ordered = ["paired_scenario_gain", "same_feature_ivr", "A0"]
    for i, method in enumerate(ordered):
        independent = compared[compared.scorer.eq(method) & compared.seed.ne(config["development_seed"])]
        axes[1].scatter(independent.observed_regret_nrmse, np.full(len(independent), i), s=21, color="#31758b")
        axes[1].scatter(independent.observed_regret_nrmse.mean(), i, marker="D", s=44, color="#aa4c30")
    axes[1].set_yticks(range(3), ["Paired residual", "Feature IVR", "Replay A0"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Independent-seed cold regret")
    fig.suptitle("Archived L525 B32 reranking, three arms per seed")
    fig_path = output / "scenario_reranking.png"
    fig.savefig(fig_path, dpi=175)
    plt.close(fig)
    write_new(output / "evaluation_manifest.json", {
        "sealed_score_manifest_sha256": sha(output / "score_manifest.json"), "scored_outcome_hashes": outcome_hashes,
        "written_outputs_sha256": {p: sha(output / p) for p in (
            "score_vs_cold.csv", "per_seed_regret.csv", "cohort_summary.csv", fig_path.name,
        )},
        "new_candidate_truth_reads": 0, "development_metric_scalar_reads": len(scores),
        "development_label_reads": 0, "test_label_reads": 0, "wall_seconds": perf_counter() - started,
    })
    print(cohort_data.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("score", "evaluate"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (score if args.phase == "score" else evaluate)(args.output)


if __name__ == "__main__":
    main()
