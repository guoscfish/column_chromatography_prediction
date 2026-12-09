"""Held-forward qualification of regional working covariance on known N0 residuals."""
from pathlib import Path
import time

import numpy as np
import pandas as pd

from . import prequential_qualification as pre

OUTPUT = pre.V5 / "results/working_covariance"
FEATURE = "EA_fraction"
FLOOR, CEILING = 0.05, 20.0
SHRINKAGE = 32
REGION_EDGES = [-np.inf, 0.05, 0.2, np.inf]
RESIDUALS = ["V1_q50_residual_l333_sd", "V2_q50_residual_l333_sd"]


def clipped_covariance(data):
    cov = np.cov(data, rowvar=False)
    eigenvalues, basis = np.linalg.eigh(cov)
    return (basis * np.clip(eigenvalues, FLOOR, CEILING)) @ basis.T


def evaluate(label, centered, matrices, test):
    roots = np.linalg.cholesky(matrices)
    standardized = np.linalg.solve(roots, centered[..., None]).squeeze(-1)
    squared = np.einsum("ij,ij->i", standardized, standardized)
    logdet = 2 * np.log(np.diagonal(roots, axis1=-2, axis2=-1)).sum(axis=1)
    output = test[["seed", "sample_id", "canonical_smiles", "region", "preselection_budget"]].copy()
    output["model"] = label
    output["gaussian_working_nll"] = 0.5 * (squared + logdet + 2 * np.log(2 * np.pi))
    output["conditional_mahalanobis_squared"] = squared
    return output


def main():
    started = time.perf_counter()
    feedback_path = pre.OUTPUT / "feedback.csv"
    feedback = pd.read_csv(feedback_path)
    features = pre.a.seq.load_features(pre.a.seq.SOURCE_DATA)
    parts = features["PE/EA"].str.split("/", expand=True).astype(float)
    features[FEATURE] = parts[1] / parts.sum(axis=1)
    merged = feedback.merge(features[["sample_id", "canonical_smiles", FEATURE]], on="sample_id", validate="many_to_one")
    merged["region"] = pd.cut(merged[FEATURE], bins=REGION_EDGES, labels=["EA≤5%", "EA>5–20%", "EA>20%"])
    if merged.region.isna().any():
        raise RuntimeError("Unclassified public PE/EA support")
    observations, receipts = [], []
    for seed, state in merged.groupby("seed"):
        train = state.loc[state.preselection_budget.le(429)]
        test = state.loc[state.preselection_budget.ge(461)]
        train = train.loc[~train.canonical_smiles.isin(test.canonical_smiles)]
        if len(train) < 40 or len(test) != 64:
            raise RuntimeError("Held-forward molecule-independent support too small")
        global_cov = clipped_covariance(train[RESIDUALS].to_numpy())
        common_center = train[RESIDUALS].mean().to_numpy()
        regional = {}
        for region in test.region.cat.categories:
            subset = train.loc[train.region.eq(region)]
            n = subset.canonical_smiles.nunique()
            # Shrink by distinct molecule count. Use global covariance in sparse cells.
            local_weight = n / (n + SHRINKAGE) if n >= 8 else 0.0
            local_cov = clipped_covariance(subset[RESIDUALS].to_numpy()) if local_weight else global_cov
            regularized = local_weight * local_cov + (1 - local_weight) * global_cov
            regional[region] = regularized
            receipts.append({"seed": seed, "region": str(region), "train_molecules": n,
                             "held_forward_rows": int(test.region.eq(region).sum()),
                             "weight_local": local_weight,
                             "covariance": regularized.tolist(),
                             "condition_number": float(np.linalg.cond(regularized))})
        target = test[RESIDUALS].to_numpy() - common_center
        for name, matrices in (
            ("unit", np.repeat(np.eye(2)[None], len(test), axis=0)),
            ("global", np.repeat(global_cov[None], len(test), axis=0)),
            ("EA_shrunk", np.stack([regional[key] for key in test.region])),
        ):
            observations.append(evaluate(name, target, matrices, test))
    results = pd.concat(observations, ignore_index=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT / "held_forward_nll.csv", index=False)
    comparison = results.groupby(["seed", "model"])["gaussian_working_nll"].mean().unstack()
    comparison["global_minus_unit"] = comparison["global"] - comparison["unit"]
    comparison["EA_shrunk_minus_global"] = comparison["EA_shrunk"] - comparison["global"]
    comparison.to_csv(OUTPUT / "paired_nll.csv")
    pre.a.seq._write_json_once(OUTPUT / "receipt.json", {
        "prequential_feedback_sha256": pre.a.sha256_file(feedback_path),
        "train_prior_budgets": [333, 365, 397, 429], "test_prior_budgets": [461, 493],
        "purged_train_molecules_overlapping_holdout": True, "current_U_true_labels": 0,
        "development_labels": 0, "test_labels": 0, "new_neural_fits": 0,
        "wall_seconds": time.perf_counter() - started, "training_covariances": receipts,
    })
    print(comparison.round(5))


if __name__ == "__main__":
    main()
