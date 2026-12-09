"""Compare aligned pre- and post-refit Jacobian kernels on a fixed X-only support."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
SPLITS = ROOT / "studies/active_learning/qgeognn_v2_row_sequential_b32/splits"
SEEDS = (157, 887, 2357, 6101, 12203)
ROUNDS = range(3, 11)
GRADIENT_BANK = "acquisition_artifacts/gradient_bank.npy"


def sha_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def ordered_hash(values):
    return hashlib.sha256(json.dumps(list(values), ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def read_bound(directory, name, hashes):
    path = directory / name
    if sha_file(path) != hashes[name]:
        raise ValueError(f"Wrong artifact bytes {path}")
    return np.load(path, allow_pickle=False)


def source_state(directory, seed, step, ids, roles):
    fit_path = directory / "fit_receipt.json"
    fit = json.loads(fit_path.read_text())
    selection = json.loads((directory / "selection_receipt.json").read_text())
    contract = selection["acquisition_contract"]
    if (fit["seed"] != seed or fit["round"] != step or fit["active_labels"] != 333 + 32 * step
            or fit["test_truth_access_count"] != 0 or selection["test_truth_access_count"] != 0
            or (contract["outer_seed"], contract["source_round"]) != (seed, step)
            or contract["source_checkpoint_sha256"] != fit["fit"]["checkpoint_sha256"]
            or contract["source_checkpoint_state_hash"] != fit["fit"]["checkpoint_state_hash"]
            or selection["fit_receipt_sha256"] != sha_file(fit_path)):
        raise ValueError(f"Selection and fit bindings disagree in {directory}")
    L = read_bound(directory, "labeled_indices.npy", fit["files"])
    U = read_bound(directory, "unlabeled_indices.npy", fit["files"])
    indices = np.r_[L, U]
    val = read_bound(directory, "validation_indices.npy", fit["files"])
    if (ordered_hash(ids[L]) != contract["ordered_labeled_ids_hash"]
            or ordered_hash(ids[U]) != contract["ordered_pool_ids_hash"]
            or not np.array_equal(np.sort(indices), np.flatnonzero(np.isin(roles, ["l0", "u0"])))
            or not np.array_equal(val, np.flatnonzero(roles == "validation"))):
        raise ValueError(f"Invalid row binding at {directory}")
    bound_bank = read_bound(directory, GRADIENT_BANK, selection["files"])
    bound_latent = read_bound(directory, "latent.npy", fit["files"])
    prediction = read_bound(directory, "validation_predictions.npy", fit["files"])
    if not (bound_bank.shape == (3330, 2, 512) and bound_latent.shape == (3330, 128)
            and prediction.shape == (416, 6)):
        raise ValueError(f"Unexpected state array shapes at {directory}")
    lookup = np.full(len(ids), -1, dtype=int)
    lookup[indices] = np.arange(len(indices))
    return (lookup, bound_bank, bound_latent, prediction[:, [1, 4]], U, fit, selection)


def centered_gram(features):
    centered = features - features.mean(axis=0)
    return centered @ centered.T


def cosine(a, b):
    return float(np.vdot(a, b) / np.sqrt(np.vdot(a, a) * np.vdot(b, b)))


def top_subspace(gram, rank=10):
    return eigh(gram, subset_by_index=(len(gram) - rank, len(gram) - 1))[1]


def representations(state, support):
    lookup, bank, latent, *_ = state
    j = bank[lookup[support]].astype(float).reshape(-1, 512)
    h = latent[lookup[support]].astype(float)
    g_j, g_h = centered_gram(j), centered_gram(h)
    return g_j, g_h, top_subspace(g_j), j


def analyze(inputs, output, figures):
    started = perf_counter()
    results, bindings = [], []
    for seed in SEEDS:
        split_path = SPLITS / f"row_seed_{seed}.csv"
        split = pd.read_csv(split_path, usecols=["canonical_index", "sample_id", "role"])
        if not np.array_equal(split.canonical_index.to_numpy(), np.arange(len(split))):
            raise ValueError(f"Noncanonical role order in {split_path}")
        ids, roles = split.sample_id.to_numpy(), split.role.to_numpy()
        base = inputs / f"trajectories_a100/rounds/gradient_ivr32-{seed}"
        states = [source_state(base / f"round_{step:02d}", seed, step, ids, roles) for step in ROUNDS]
        support_pool = sorted(set.intersection(*(set(state[4]) for state in states)))
        support = np.sort(np.random.default_rng(seed + 707).choice(support_pool, 256, replace=False))
        features = [representations(state, support) for state in states]
        for state in states:
            fit, sel = state[-2:]
            bindings.append({"seed": seed, "active_labels": fit["active_labels"],
                             "checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
                             "checkpoint_state_hash": fit["fit"]["checkpoint_state_hash"],
                             "selection_sha256": sha_file(base / f"round_{fit['round']:02d}/selection_receipt.json"),
                             "fit_sha256": sel["fit_receipt_sha256"],
                             "bank_sha256": sel["files"][GRADIENT_BANK],
                             "latent_sha256": fit["files"]["latent.npy"],
                             "validation_predictions_sha256": fit["files"]["validation_predictions.npy"],
                             "split_sha256": sha_file(split_path),
                             "fixed_u_probe_indices": json.dumps(support.tolist())})
        for i, (a, b) in enumerate(zip(features[:-1], features[1:], strict=True)):
            pred_a, pred_b = states[i][3], states[i + 1][3]
            shift = np.sqrt(np.mean((pred_b - pred_a) ** 2, axis=0))
            results.append({"seed": seed, "from_labels": 333 + 32 * ROUNDS[i],
                            "to_labels": 333 + 32 * ROUNDS[i + 1],
                            "outer_refit_gain": states[i][-2]["validation"]["combined_normalized_rmse"] -
                                                states[i + 1][-2]["validation"]["combined_normalized_rmse"],
                            "jacobian_gram_cka": cosine(a[0], b[0]), "latent_gram_cka": cosine(a[1], b[1]),
                            "jacobian_top10_subspace_alignment": float(np.linalg.norm(a[2].T @ b[2], "fro") ** 2 / 10),
                            "jacobian_aligned_parameter_cosine": cosine(a[3], b[3]),
                            "dev_q50_shift_rmse_v1_ml": float(shift[0]),
                            "dev_q50_shift_rmse_v2_ml": float(shift[1]),
                            "fixed_probe_rows": 256, "eligible_common_u_rows": len(support_pool)})
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    paired = pd.DataFrame(results)
    paired.to_csv(output / "gradient_drift_pairs.csv", index=False)
    pd.DataFrame(bindings).to_csv(output / "gradient_drift_bindings.csv", index=False)
    summary = paired.drop(columns=["seed"]).groupby("from_labels").median()
    summary.to_csv(output / "gradient_drift_median.csv")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "figure.dpi": 160})
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.15), layout="constrained")
    for axis, metrics in zip(axes, [
            [("jacobian_gram_cka", "Jacobian CKA", "#166167"), ("latent_gram_cka", "Latent CKA", "#ac563d")],
            [("jacobian_top10_subspace_alignment", "Top-10 kernel subspace", "#214c78"),
             ("jacobian_aligned_parameter_cosine", "Jacobian cosine", "#a56d19")]], strict=True):
        for key, label, color in metrics:
            for _, task in paired.groupby("seed"):
                axis.plot(task.from_labels, task[key], color=color, alpha=.22, linewidth=.8)
            axis.plot(summary.index, summary[key], "o-", color=color, label=label, linewidth=1.75, markersize=4)
        axis.set_xlabel("Labels before each B32")
        axis.legend(frameon=False, loc="lower right")
        axis.grid(axis="y", alpha=.17)
    axes[0].set_ylabel("Similarity before and after refit")
    fig.savefig(figures / "v3_gradient_kernel_stability.pdf", bbox_inches="tight")
    fig.savefig(figures / "v3_gradient_kernel_stability.png", bbox_inches="tight")
    receipt = {"states": len(bindings), "adjacent_pairs": len(paired), "test_truth_reads": 0,
               "new_gradient_extractions": 0, "new_fits": 0, "api_calls": 0,
               "wall_seconds": perf_counter() - started}
    (output / "gradient_drift_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "results/gradient_drift")
    parser.add_argument("--figures", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    analyze(args.inputs, args.output, args.figures)
