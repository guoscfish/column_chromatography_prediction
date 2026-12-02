"""Replay frozen V3 mechanism evidence using features and development labels only."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr

from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v2_20261127.audit_purellm import geometry_pairs, validation_response
from ..numerical_al_v2_20261127.summarize_local_response import features
from .admission import formal_partition
from .fixed_chemical import fixed_chemical_matrix
from .summarize import CONFIG, CONFIG_PATH, SCORE, read_json, verify_files


KEY_BUDGETS = {333, 525, 813, 1005}
CHEMICAL_FEATURES = ("EA_fraction", "V/ul", "Volume of loading solvent/ul", "loading solvent")


def radii(before, after=None):
    result = {
        "mean_nearest_labeled": float(before.mean()),
        "p90_nearest_labeled": float(np.quantile(before, 0.9)),
        "max_nearest_labeled": float(before.max()),
    }
    if after is not None:
        result["mean_reduction_fraction"] = float(1 - after.mean() / before.mean()) if before.mean() else 0.0
        result["max_reduction_fraction"] = float(1 - after.max() / before.max()) if before.max() else 0.0
    return result


def put(target, prefix, values):
    target.update({f"{prefix}_{name}": value for name, value in values.items()})


def ensemble_quality(predictions, truth):
    if predictions.shape != (3, len(truth), 6) or not np.isfinite(predictions).all():
        raise RuntimeError("Hybrid ensemble diagnostics have invalid member or validation order")
    q50 = predictions[:, :, [1, 4]].astype(float)
    centered = (q50 - q50.mean(axis=0)).reshape(len(q50), -1)
    energy = np.linalg.svd(centered, compute_uv=False) ** 2
    energy = energy[energy > energy.max() * 1e-12] if energy.max() else np.empty(0)
    probability = energy / energy.sum() if len(energy) else energy
    variance = q50.var(axis=0)
    error2 = (q50[0] - truth) ** 2
    result = {"numerical_rank": int(len(energy)),
              "effective_rank": float(np.exp(-np.sum(probability * np.log(probability)))) if len(energy) else 0.0}
    for i in range(2):
        if np.ptp(variance[:, i]) and np.ptp(error2[:, i]):
            result[f"V{i + 1}_variance_vs_dev_squared_error_spearman"] = float(
                spearmanr(variance[:, i], error2[:, i]).statistic)
    return result


def audit_seed(root, data, seed, *, key_budgets=KEY_BUDGETS, terminal=None):
    partition = formal_partition(seed)
    roles = {role: partition.loc[partition.role.eq(role), "canonical_index"].to_numpy(int)
             for role in ("l0", "u0", "validation")}
    l0, u0, validation = (roles[role] for role in ("l0", "u0", "validation"))
    ids = data.sample_id.tolist()
    lookup = {sample: row for row, sample in enumerate(ids)}
    truth = RestrictedLabelStore(SOURCE_DATA, partition).reveal([ids[i] for i in validation], "initial_fit")
    outer = np.r_[l0, u0]
    local_index = dict(zip(outer.tolist(), range(len(outer)), strict=True))
    chemical = fixed_chemical_matrix(data, l0, u0)
    molecule_total = data.iloc[outer].canonical_smiles.nunique()
    geometries, batches, local_responses, ensembles, supports = [], [], [], [], {}
    for setup in CONFIG["methods"]:
        method = setup["id"]
        target = root / "rounds" / f"{method}-{seed}"
        for directory in sorted(target.glob("round_*")):
            if terminal is not None and CONFIG["common_initial_labels"] + CONFIG["batch_size"] * int(
                directory.name.removeprefix("round_")
            ) > terminal:
                continue
            fit_path = directory / "fit_receipt.json"
            if not fit_path.is_file():
                continue
            fit = read_json(fit_path)
            if fit["test_truth_access_count"] != 0 or (fit["seed"], fit["method"]) != (seed, method):
                raise RuntimeError("invalid fit evidence")
            fit_files = {name: digest for name, digest in fit["files"].items() if name.endswith(".npy")}
            verify_files(directory, fit_files)
            budget = fit["active_labels"]
            identity = {"method": method, "seed": seed, "active_labels": budget}
            labeled = np.load(directory / "labeled_indices.npy", allow_pickle=False)
            pool = np.load(directory / "unlabeled_indices.npy", allow_pickle=False)
            order = np.r_[labeled, pool]
            latency = np.load(directory / "latent.npy", allow_pickle=False)
            if (len(labeled) != budget or not np.array_equal(np.sort(order), np.sort(outer))
                    or not np.array_equal(labeled[:len(l0)], l0) or latency.shape != (len(outer), 128)
                    or not np.isfinite(latency).all()
                    or not np.array_equal(np.load(directory / "validation_indices.npy", allow_pickle=False), validation)):
                raise RuntimeError("frozen row order or latent diagnostics changed")
            lx = [local_index[int(index)] for index in labeled]
            ux = [local_index[int(index)] for index in pool]
            chemical_before = chemical[np.ix_(ux, lx)].min(axis=1)
            latent_before = cdist(latency[budget:], latency[:budget], metric="sqeuclidean").min(axis=1)
            known_molecules = set(data.iloc[labeled].canonical_smiles)
            row = {**identity, "labeled_molecules": len(known_molecules),
                   "labeled_molecule_fraction_of_outer": len(known_molecules) / molecule_total}
            put(row, "chemical", radii(chemical_before))
            put(row, "latent", radii(latent_before))
            supports[(method, budget)] = set(labeled.tolist()) - set(l0.tolist())
            estimates = np.load(directory / "validation_predictions.npy", allow_pickle=False)
            if estimates.shape != (len(validation), 6) or not np.isfinite(estimates).all():
                raise RuntimeError("invalid fitted validation predictions")
            local_responses.extend({**identity, **result} for result in validation_response(
                data, validation, truth, estimates[:, [1, 4]]
            ))
            selection_path = directory / "selection_receipt.json"
            if selection_path.is_file():
                selection = read_json(selection_path)
                if selection["fit_receipt_sha256"] != sha256_file(fit_path) or selection["test_truth_access_count"]:
                    raise RuntimeError("selection is not tied to the frozen source fit")
                listed = selection["outgoing_ids"]
                chosen = np.asarray([lookup[key] for key in listed], dtype=int)
                if len(chosen) != CONFIG["batch_size"] or len(set(chosen)) != len(chosen):
                    raise RuntimeError("selection must be a unique B32")
                pool_position = {index: i for i, index in enumerate(pool)}
                picked = [pool_position[index] for index in chosen]
                cx = [local_index[index] for index in chosen]
                chemical_after = np.minimum(chemical_before, chemical[np.ix_(ux, cx)].min(axis=1))
                latent_chosen = latency[budget + np.asarray(picked)]
                latent_after = np.minimum(latent_before, cdist(
                    latency[budget:], latent_chosen, metric="sqeuclidean"
                ).min(axis=1))
                selected_frame = data.iloc[chosen]
                chosen_molecules = set(selected_frame.canonical_smiles)
                batch = {**identity, "distinct_molecules": len(chosen_molecules),
                         "new_molecules": len(chosen_molecules - known_molecules),
                         "repeat_molecule_fraction": 1 - len(chosen_molecules) / len(chosen),
                         "chemical_mean_pairwise_distance": float(chemical[np.ix_(cx, cx)][
                             np.triu_indices(len(cx), 1)].mean()),
                         "latent_mean_pairwise_sq_distance": float(pdist(latent_chosen, "sqeuclidean").mean())}
                for key in CHEMICAL_FEATURES:
                    batch[f"selected_levels_{key}"] = selected_frame[key].nunique()
                put(batch, "chemical", radii(chemical_before, chemical_after))
                put(batch, "latent", radii(latent_before, latent_after))
                audit = selection["acquisition_contract"].get("audit", {})
                for name in ("initial_risk", "final_risk", "selected_gradient_norm_mean", "mean_pairwise_absolute_cosine"):
                    if name in audit:
                        batch[name] = audit[name]
                bank_name = "acquisition_artifacts/gradient_bank.npy"
                if bank_name in selection["files"]:
                    verify_files(directory, {bank_name: selection["files"][bank_name]})
                    bank = np.load(directory / bank_name, allow_pickle=False, mmap_mode="r")
                    if bank.shape != (len(outer), 2, 512):
                        raise RuntimeError("gradient coordinates differ from frozen V2 definition")
                    gradients = np.asarray(bank[budget + np.asarray(picked)], dtype=float).reshape(len(picked), -1)
                    magnitude = np.linalg.norm(gradients, axis=1)
                    if not np.isfinite(magnitude).all():
                        raise RuntimeError("nonfinite selected gradients")
                    axes = gradients[magnitude > 0] / magnitude[magnitude > 0, None]
                    batch["selected_gradient_norm_mean"] = float(magnitude.mean())
                    batch["nonzero_selected_gradient_rows"] = len(axes)
                    if len(axes) > 1:
                        cosine = np.abs(axes @ axes.T)
                        batch["mean_pairwise_absolute_cosine"] = float(cosine[np.triu_indices(len(axes), 1)].mean())
                fit_next = target / f"round_{fit['round'] + 1:02d}" / "fit_receipt.json"
                if fit_next.is_file():
                    next_fit = read_json(fit_next)
                    batch["observed_development_nrmse_gain"] = fit["validation"][SCORE] - next_fit["validation"][SCORE]
                for contrast in geometry_pairs(data, labeled, chosen):
                    batches.append({**identity, **contrast})
                if "validation_member_predictions.npy" in selection["files"] and budget in key_budgets:
                    verify_files(directory, {"validation_member_predictions.npy": selection["files"][
                        "validation_member_predictions.npy"]})
                    members = np.load(directory / "validation_member_predictions.npy", allow_pickle=False)
                    if not np.array_equal(members[0], estimates):
                        raise RuntimeError("Hybrid member zero is not the actual frozen main prediction")
                    ensembles.append({**identity, **ensemble_quality(members, truth)})
                row.update(batch)
            geometries.append(row)
    complement = []
    for budget in sorted(key_budgets - {333}):
        tables = [(method, support) for (method, labels), support in supports.items() if labels == budget]
        for (method, left), (other, right) in combinations(tables, 2):
            common = len(left & right)
            complement.append({"seed": seed, "active_labels": budget, "method": method, "other": other,
                               "intersection": common, "left_only": len(left) - common,
                               "right_only": len(right) - common,
                               "jaccard": common / len(left | right) if left | right else None})
    return geometries, batches, local_responses, ensembles, complement


def analyze(root, output, *, key_budgets=KEY_BUDGETS, terminal=None):
    if sha256_file(SOURCE_DATA) != CONFIG["source_data_sha256"]:
        raise RuntimeError("canonical dataset differs from the frozen run")
    output.mkdir(parents=True, exist_ok=True)
    data = features()
    names = ("round_coverage", "strict_batch_pairs", "validation_local_response", "ensemble_quality", "support_overlap")
    gathered = {name: [] for name in names}
    for seed in CONFIG["seeds"]:
        results = audit_seed(root, data, seed, key_budgets=key_budgets, terminal=terminal)
        for name, rows in zip(names, results, strict=True):
            gathered[name].extend(rows)
    artifacts = {}
    for name, rows in gathered.items():
        path = output / f"{name}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        artifacts[path.name] = sha256_file(path)
    plots = pd.DataFrame(gathered["round_coverage"])
    if len(plots) and "new_molecules" in plots:
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for method, group in plots.groupby("method", sort=False):
            for field, ax in zip(("new_molecules", "chemical_mean_reduction_fraction"), axes, strict=True):
                curve = group.groupby("active_labels")[field].agg(["mean", "count"]).dropna()
                curve = curve[curve["count"].eq(len(CONFIG["seeds"]))]
                if len(curve):
                    ax.plot(curve.index, curve["mean"], marker=".", label=method)
        axes[0].set(xlabel="Active labels", ylabel="Novel molecules in B32")
        axes[1].set(xlabel="Active labels", ylabel="Fixed chemical mean radius reduction")
        if axes[0].lines:
            axes[0].legend(frameon=False, fontsize=8)
        figure.tight_layout()
        chart = output / "selection_mechanisms.png"
        figure.savefig(chart, dpi=170)
        plt.close(figure)
        artifacts[chart.name] = sha256_file(chart)
    receipt = {
        "scope": "sealed V3 states only; development validation and feature-only acquisition geometry",
        "fixed_chemical_scale": "per-seed L333",
        "fits": 0, "new_label_reveals": 0, "test_truth_access_count": 0,
        "frozen_config_sha256": sha256_file(CONFIG_PATH),
        "counts": {name: len(rows) for name, rows in gathered.items()},
        "artifacts_sha256": artifacts,
    }
    if terminal is not None:
        receipt["terminal_labels"] = terminal
        receipt["key_budgets"] = sorted(key_budgets)
    atomic_json(output / "mechanism_receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.run_root, args.output)


if __name__ == "__main__":
    main()
