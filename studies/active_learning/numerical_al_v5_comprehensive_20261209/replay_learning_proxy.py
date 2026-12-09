"""Score an outcome-blind virtual q50 update on a historical L333 menu."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2 import runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from ..numerical_al_v2_20261127.gradients import extract_bank
from ..numerical_al_v2_20261127.states import CONFIG, PREREG, load_model
from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from .crossfit import split_folds


def virtual_gain(batch, target, target_error, bias, covariance):
    """Expected normalized MSE decrease under a one-step linear ridge update."""
    design = batch.reshape(-1, batch.shape[-1])
    targets = target.reshape(-1, target.shape[-1])
    operator = solve(np.eye(len(design)) + design @ design.T, design @ targets.T, assume_a="pos").T
    mean_update = operator @ np.tile(bias, len(batch))
    by_candidate = operator.reshape(len(targets), len(batch), 2)
    variance = np.einsum("rki,ij,rkj->r", by_candidate, covariance, by_candidate)
    residual = target_error.reshape(-1)
    benefit = 2 * residual * mean_update - np.square(mean_update) - variance
    alignment = float((targets.T @ residual) @ (design.T @ np.tile(bias, len(batch)))
                      / (len(residual) * len(design)))
    return float(benefit.mean()), alignment, float(variance.mean())


def run_seed(args, cases, seed):
    folder = args.crossfit / f"seed_{seed}" / "L333" / "compound"
    path = folder / "crossfit_receipt.json"
    fit_path = folder / "fold_0" / "scope.json"
    crossfit, scope = seq._json(path), seq._json(fit_path)
    context = seq.SequentialSeedContext(seed, formal_partition(seed), args.output / "contexts" / str(seed), PREREG)
    labeled, pool = context.roles["l0"], context.roles["u0"]
    groups = context.data.iloc[labeled].canonical_smiles.to_numpy(dtype=str)
    fold = next(split_folds(groups, "compound", seed))
    scope_rows = {"train": fold.train, "stop": fold.stop, "calibration": fold.calibration, "score": fold.score}
    hashes = {role: ids_hash(context.ids(labeled[rows])) for role, rows in scope_rows.items()}
    checkpoint = fit_path.parent / "best.pt"
    if (crossfit["rows"] != 333 or crossfit["scheme"] != "compound"
            or sha256_file(fit_path) != crossfit["folds"][0]["scope_sha256"]
            or sha256_file(checkpoint) != scope["fit"]["checkpoint_sha256"]
            or scope["role_ids_hashes"] != hashes or scope["test_truth_access_count"]
            or scope["official_validation_fit_or_tuning_rows"]
            or scope["score_shared_compounds_with_train"] or scope["calibration_shared_compounds_with_train"]):
        raise RuntimeError("E4 requires a verified compound-disjoint QGeoGNN fold")
    lookup = {identifier: int(row) for identifier, row in zip(context.ids(pool), pool, strict=True)}
    candidates = []
    for row in cases.itertuples():
        ids = json.loads(row.B32_ordered_ids)
        if len(ids) != 32 or len(set(ids)) != 32 or stable_hash(ids) != row.B32_ordered_hash:
            raise RuntimeError("Historical B32 menu has changed")
        candidates.append((row.arm, row.B32_ordered_hash, [lookup[value] for value in ids]))
    if len({tuple(rows) for _, _, rows in candidates}) < 3:
        raise RuntimeError("Too few distinct historical outcomes in the E4 replay")
    unique = sorted({item for _, _, rows in candidates for item in rows})
    target_indices = labeled[fold.score]
    ordered = np.r_[target_indices, unique]
    scale = np.array([context.preprocessing["target_scales"][name] for name in ("V1", "V2")])
    model = load_model(checkpoint, scope["fit"]["checkpoint_state_hash"])
    known = np.r_[fold.calibration, fold.score]
    predictions, order = runner.predict_outputs(model, context.atom, context.angle, labeled[known])
    if not np.array_equal(order, labeled[known]):
        raise RuntimeError("Cross-fit q50 score/calibration order changed")
    error = (context.l0_truth[known] - predictions[:, (1, 4)]) / scale
    calibration, target_error = np.split(error, [len(fold.calibration)])
    bias = calibration.mean(axis=0)
    covariance = np.cov(calibration, rowvar=False) + 1e-8 * np.eye(2)
    settings = CONFIG["acquisition"]["gradient"]
    key = (settings["sketch_dimension"], seed + settings["projection_seed_offset"])
    start = time.perf_counter()
    jacobian = extract_bank(model, zip(*runner.loader_pair(context.atom, context.angle, ordered, 1)),
                            ordered, maps=[key])[key] / scale[None, :, None]
    seconds = time.perf_counter() - start
    target = jacobian[:len(target_indices)]
    positions = {value: index + len(target_indices) for index, value in enumerate(unique)}
    records = []
    scope_hash = sha256_file(fit_path)
    for arm, digest, rows in candidates:
        gain, alignment, variance = virtual_gain(
            jacobian[[positions[row] for row in rows]], target, target_error, bias, covariance,
        )
        records.append({
            "seed": seed, "arm": arm, "B32_ordered_hash": digest, "expected_mse_gain": gain,
            "gradient_alignment": alignment, "virtual_update_variance_cost": variance,
            "target_rows": len(target_indices), "calibration_rows": len(fold.calibration),
            "one_shared_jacobian_seconds": seconds, "scope_sha256": scope_hash,
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--crossfit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[157, 887, 2357, 6101, 12203])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    columns = ["study", "seed", "budget", "arm", "B32_ordered_ids", "B32_ordered_hash"]
    plan = pd.read_csv(args.history, usecols=columns)
    plan = plan.loc[plan.study.eq("V4 common") & plan.budget.eq(333) & plan.seed.isin(args.seeds)]
    plan = plan.dropna(subset=["B32_ordered_ids"]).drop_duplicates(["seed", "B32_ordered_hash"])
    if set(plan.seed) != set(args.seeds):
        raise RuntimeError("Missing historical V4 common-state menu")
    with threadpool_limits(2):
        scores = pd.DataFrame([row for seed, group in plan.groupby("seed") for row in run_seed(args, group, seed)])
    path = args.output / "scores_before_outcome_join.csv"
    seq._write_csv_once(path, scores)
    seq._write_json_once(args.output / "pre_outcome_seal.json", {
        "scores_sha256": sha256_file(path), "source": "archived V4 L333 common same-state menu",
        "scoring_model": "independent compound fold 0 of the new V5 end-to-end cross-fit",
        "used_formal_development_metrics_for_scoring": False, "test_truth_access_count": 0,
    })
    keys = ["seed", "arm", "B32_ordered_hash"]
    outcomes = pd.read_csv(args.history, usecols=["study", "budget", "nrmse_gain", *keys])
    outcomes = outcomes.loc[outcomes.study.eq("V4 common") & outcomes.budget.eq(333)]
    joined = scores.merge(outcomes[[*keys, "nrmse_gain"]], on=keys, validate="one_to_one")
    if len(joined) != len(scores):
        raise RuntimeError("Virtual proxy did not join all sealed batches to real archival fits")
    metrics = []
    for seed, rows in joined.groupby("seed"):
        for name in ("expected_mse_gain", "gradient_alignment"):
            rho = float(spearmanr(rows[name], rows.nrmse_gain).statistic)
            chosen = rows.loc[rows[name].idxmax()]
            metrics.append({"seed": int(seed), "proxy": name, "batches": len(rows),
                            "spearman": rho, "selected_arm": chosen.arm, "selected_gain": chosen.nrmse_gain,
                            "best_archive_gain": rows.nrmse_gain.max()})
    seq._write_csv_once(args.output / "scored_historical_batches.csv", joined)
    seq._write_csv_once(args.output / "within_seed_spearman.csv", pd.DataFrame(metrics))
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
