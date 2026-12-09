"""Recompute strict contrasts and their Gradient-IVR posterior scale on fixed dev support."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tarfile
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from physical_dev_bank import FROZEN, ROOT, SEEDS, SOURCE_DATA, STUDY, _partition, frozen_members, require
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import PHYSICAL_KEYS, strict_pairs
from studies.active_learning.numerical_al_v2_20261127.posterior import gradient_posterior_factors
from studies.active_learning.numerical_al_v2_20261127.summarize_local_response import features

AXES = {
    "EA_fraction": "EA fraction", "V/ul": "Sample volume",
    "Volume of loading solvent/ul": "Loading-solvent volume",
    "Flow mL/min": "Flow", "loading solvent": "Loading-solvent identity",
}


def archived_l333(seed, members):
    frame = json.loads(members[seed, "fit_receipt.json"])
    ordered = [np.load(BytesIO(members[seed, name]), allow_pickle=False)
               for name in ("labeled_indices.npy", "unlabeled_indices.npy")]
    directory = f"seed_{seed}"
    with tarfile.open(FROZEN / f"cpu_jacobians/{directory}.tar.gz") as archive:
        raw = archive.extractfile(f"{directory}/gradient_bank.npy").read()
        record = json.load(archive.extractfile(f"{directory}/gradient_bank.receipt.json"))
    require(sha256(raw).hexdigest() == record["bank_sha256"]
            and record["checkpoint_sha256"] == frame["fit"]["checkpoint_sha256"]
            and record["checkpoint_state_hash"] == frame["fit"]["checkpoint_state_hash"]
            and record["ordered_labeled_ids_sha256"] == frame["labeled_ids_hash"]
            and record["ordered_pool_ids_sha256"] == frame["pool_ids_hash"]
            and record["test_truth_access_count"] == 0, f"{seed}: invalid L333 bank lineage")
    return np.load(BytesIO(raw), allow_pickle=False), ordered, frame, record["bank_sha256"]


def archived_l525(seed, root):
    folder = root / f"seed_{seed}/numerical"
    fit_path = folder / "v4_fit_receipt.json"
    frame = json.loads(fit_path.read_text())
    receipt = json.loads((folder / "v3_selection_receipt.json").read_text())
    contract = receipt["acquisition_contract"]
    parts = [folder / name for name in ("labeled_indices.npy", "unlabeled_indices.npy")]
    require(all(sha256_file(path) == frame["files"][path.name] for path in parts), f"{seed}: L525 indices mismatch")
    bank_path = folder / "gradient_bank.npy"
    digest = sha256_file(bank_path)
    require(frame["seed"] == receipt["seed"] == seed
            and frame["active_labels"] == receipt["active_labels"] == 525
            and frame["test_truth_access_count"] == receipt["test_truth_access_count"] == 0
            and frame["method"] == "current_ivr" and receipt["method"] == "gradient_ivr32"
            and contract["source_checkpoint_sha256"] == frame["fit"]["checkpoint_sha256"]
            and contract["source_checkpoint_state_hash"] == frame["fit"]["checkpoint_state_hash"]
            and contract["ordered_labeled_ids_hash"] == frame["labeled_ids_hash"] == receipt["labeled_ids_hash"]
            and contract["ordered_pool_ids_hash"] == frame["pool_ids_hash"] == receipt["pool_ids_hash"]
            and contract["files"]["acquisition_artifacts/gradient_bank.npy"] == digest,
            f"{seed}: invalid L525 bank and receipt lineage")
    return np.load(bank_path, allow_pickle=False), [np.load(path, allow_pickle=False) for path in parts], frame, digest


def dev_data(seed, root, frame, split):
    path = root / f"seed_{seed}.npz"
    receipt = json.loads(path.with_suffix(".json").read_text())
    require(receipt["sha256"] == sha256_file(path)
            and receipt["checkpoint_sha256"] == frame["fit"]["checkpoint_sha256"]
            and receipt["checkpoint_state_hash"] == frame["fit"]["checkpoint_state_hash"],
            f"{seed}: dev prediction/Jacobian integrity")
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    validation = split.loc[split.role.eq("validation")]
    require(np.array_equal(arrays["indices"], validation.canonical_index.to_numpy())
            and list(arrays["ids"]) == validation.sample_id.tolist()
            and stable_hash(arrays["ids"].tolist()) == receipt["ids_hash"]
            and arrays["gradient"].shape == (416, 2, 512)
            and arrays["q50"].shape == (416, 2)
            and np.isfinite(arrays["gradient"]).all()
            and np.isfinite(arrays["scales"]).all() and (arrays["scales"] > 0).all(),
            f"{seed}: dev support or fixed scales mismatch")
    return arrays, receipt


def contrast_rows(table, dev, truth, factors, seed, budget, checkpoint):
    dev_table = table.iloc[dev["indices"]].reset_index(drop=True).dropna(subset=list(PHYSICAL_KEYS))
    for axis, a, b in strict_pairs(dev_table):
        jac_a, jac_b = dev["gradient"][a].mean(axis=0), dev["gradient"][b].mean(axis=0)
        post_a, post_b = factors[a].mean(axis=0), factors[b].mean(axis=0)
        delta = (truth[b].mean(axis=0, dtype=np.float64)
                 - truth[a].mean(axis=0, dtype=np.float64))
        predicted = (dev["q50"][b].mean(axis=0, dtype=np.float64)
                     - dev["q50"][a].mean(axis=0, dtype=np.float64))
        level_a, level_b = dev_table.loc[a[0], axis], dev_table.loc[b[0], axis]
        spacing = level_b - level_a if axis != "loading solvent" else np.nan
        effective_spacing = spacing
        if axis == "V/ul":
            effective_spacing *= dev_table.loc[a[0], "Density g/ml"]
        total_norm = np.linalg.norm(post_a) * np.linalg.norm(post_b)
        block_cos = float(np.sum(post_a * post_b) / total_norm) if total_norm else np.nan
        design = {
            "seed": seed, "budget": budget, "checkpoint_sha256": checkpoint, "axis": axis,
            "canonical_smiles": dev_table.loc[a[0], "canonical_smiles"], "a_level": level_a,
            "b_level": level_b, "a_ids": "|".join(dev["ids"][a]), "b_ids": "|".join(dev["ids"][b]),
            "model_spacing": effective_spacing, "post_block_cosine": block_cos,
            "latent_response_cov_V1_V2_ml2": float((post_b - post_a)[0] @ (post_b - post_a)[1]
                                                   * np.prod(dev["scales"])),
        }
        for i in range(2):
            scale = dev["scales"][i]
            error = delta[i] - predicted[i]
            variance = float(np.sum((post_b[i] - post_a[i]) ** 2))
            yield design | {
                "endpoint": f"V{i + 1}", "observed_contrast_ml": delta[i],
                "predicted_contrast_ml": predicted[i], "contrast_error_ml": error,
                "abs_std_error": abs(error) / scale,
                "q50_secant_ml_per_model_unit": predicted[i] / effective_spacing
                if np.isfinite(effective_spacing) and effective_spacing > 0 else np.nan,
                "jacobian_difference_l2_std": float(np.linalg.norm(jac_b[i] - jac_a[i])),
                "posterior_response_variance_std2": variance,
                "posterior_response_variance_ml2": variance * scale ** 2,
            }


def summarize(pairs):
    metrics = []
    for key, frame in pairs.groupby(["seed", "budget", "axis", "endpoint"], sort=True):
        obs, pred = frame.observed_contrast_ml, frame.predicted_contrast_ml
        error = frame.contrast_error_ml
        molecule = frame.canonical_smiles
        def macro(values):
            return values.groupby(molecule).mean().mean()
        meaningful = obs.abs() >= 0.5
        strong_match = meaningful & (pred.abs() >= 0.1) & (np.sign(obs) == np.sign(pred))
        variance = frame.posterior_response_variance_std2
        rho = spearmanr(error.abs(), variance).statistic if len(frame) >= 5 and variance.nunique() > 1 else np.nan
        active = frame.quadrant.ne("sparse_or_tied")
        low_sd, high_sd = frame.quadrant.eq("A"), frame.quadrant.eq("B")
        metrics.append(dict(zip(["seed", "budget", "axis", "endpoint"], key, strict=True)) | {
            "rows": len(frame), "molecules": frame.canonical_smiles.nunique(),
            "observed_abs_macro_ml": macro(obs.abs()), "predicted_abs_macro_ml": macro(pred.abs()),
            "amplitude_ratio_macro": macro(pred.abs()) / macro(obs.abs()) if macro(obs.abs()) else np.nan,
            "mae_macro_ml": macro(error.abs()), "rmse_macro_ml": np.sqrt(macro(error.pow(2))),
            "strong_direction_n": int(strong_match.sum()), "strong_direction_denominator": int(meaningful.sum()),
            "proxy_sd_median_ml": np.sqrt(frame.posterior_response_variance_ml2).median(),
            "spearman_abs_error_vs_latent_variance": rho,
            "quadrant_density_rows": int(active.sum()), "quadrant_A_rows": int(low_sd.sum()),
            "quadrant_B_rows": int(high_sd.sum()), "quadrant_C_rows": int(frame.quadrant.eq("C").sum()),
            "quadrant_D_rows": int(frame.quadrant.eq("D").sum()),
            "quadrant_A_molecules": frame.loc[low_sd, "canonical_smiles"].nunique(),
        })
    return pd.DataFrame(metrics)


def label_quadrants(table):
    result = pd.Series("middle", index=table.index)
    for _, frame in table.groupby(["seed", "budget", "axis", "endpoint"]):
        error, variance = frame.abs_std_error, frame.posterior_response_variance_std2
        if len(frame) < 12 or variance.nunique() < 2 or error.nunique() < 2:
            result.loc[frame.index] = "sparse_or_tied"
            continue
        low_v, high_v = variance.quantile([0.25, 0.75])
        low_e, high_e = error.quantile([0.25, 0.75])
        for code, mask in {"A": (error >= high_e) & (variance <= low_v),
                           "B": (error >= high_e) & (variance >= high_v),
                           "C": (error <= low_e) & (variance <= low_v),
                           "D": (error <= low_e) & (variance >= high_v)}.items():
            if low_v < high_v and low_e < high_e:
                result.loc[frame.index[mask]] = code
            else:
                result.loc[frame.index] = "sparse_or_tied"
    return result


def plots(pairs, summary, output):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True, layout="constrained")
    interest = ["EA_fraction", "V/ul"]
    for row, axis in enumerate(interest):
        for col, budget in enumerate((333, 525)):
            ax = axes[row, col]
            view = pairs.loc[pairs.axis.eq(axis) & pairs.budget.eq(budget)]
            for marker, (endpoint, points) in zip(("o", "s"), view.groupby("endpoint"), strict=True):
                ax.scatter(np.sqrt(points.posterior_response_variance_std2), points.abs_std_error,
                           s=15, marker=marker, alpha=.26, label=endpoint, rasterized=True)
            for quadrant, color in (("A", "#bf5137"), ("B", "#2a7180")):
                points = view.loc[view.quadrant.eq(quadrant)]
                ax.scatter(np.sqrt(points.posterior_response_variance_std2), points.abs_std_error,
                           s=23, linewidth=.6, edgecolors=color, facecolors="none", label=quadrant)
            ax.set_xscale("symlog", linthresh=.005)
            ax.set_xticks([0, .01, .1, 1, 10], ["0", "0.01", "0.1", "1", "10"])
            ax.set_yscale("symlog", linthresh=.02)
            ax.set_title(f"{AXES[axis]} · L{budget}")
            if col == 0:
                ax.set_ylabel("Absolute contrast error (standardized)")
            if row == 1:
                ax.set_xlabel("Latent contrast SD (standardized)")
    axes[0, 0].legend(loc="upper left", title="Endpoint / quadrant", fontsize=8, ncol=2)
    fig.savefig(output / "physical_response_error_vs_proxy_sd.png", dpi=250)
    fig.savefig(output / "physical_response_error_vs_proxy_sd.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.75), sharey=True, layout="constrained")
    for ax, axis in zip(axes, interest, strict=True):
        crop = summary.loc[summary.axis.eq(axis)]
        for endpoint, color in (("V1", "#b44730"), ("V2", "#176872")):
            for _, rows in crop.loc[crop.endpoint.eq(endpoint)].groupby("seed"):
                ax.plot(rows.budget, rows.amplitude_ratio_macro, color=color, alpha=.24)
            med = crop.loc[crop.endpoint.eq(endpoint)].groupby("budget").amplitude_ratio_macro.median()
            ax.plot(med.index, med, "o-", color=color, label=endpoint, lw=2)
        ax.axhline(1., color=".45", linestyle="--", lw=.8)
        ax.set_yscale("log")
        ax.set_title(AXES[axis])
        ax.set_xticks([333, 525], ["L333", "L525"])
    axes[0].set_ylabel("Predicted / observed contrast magnitude")
    axes[0].legend(loc="lower left")
    fig.savefig(output / "physical_response_amplitude_by_state.png", dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l333", required=True, type=Path)
    parser.add_argument("--l525", required=True, type=Path)
    parser.add_argument("--l525-packet", required=True, type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    table = features()
    members = frozen_members()
    per_state = []
    rows = []
    stability = []
    for seed in SEEDS:
        split = _partition(seed)
        store = RestrictedLabelStore(SOURCE_DATA, split)
        target = store.reveal(split.loc[split.role.eq("validation"), "sample_id"].tolist(), "initial_fit")
        fits = {}
        for budget, source, inputs in ((333, args.l333, archived_l333(seed, members)),
                                       (525, args.l525, archived_l525(seed, args.l525_packet))):
            bank, (labeled, pool), frame, bank_hash = inputs
            require(bank.shape == (3330, 2, 512) and len(labeled) == budget and len(pool) == 3330 - budget
                    and stable_hash(table.sample_id.iloc[labeled].tolist()) == frame["labeled_ids_hash"]
                    and stable_hash(table.sample_id.iloc[pool].tolist()) == frame["pool_ids_hash"],
                    f"{seed}: L/U membership mismatch")
            dev, receipt = dev_data(seed, source, frame, split)
            l333 = json.loads(members[seed, "fit_receipt.json"])
            scales = l333["fit"]["input"]["endpoint_scales"]
            require(np.array_equal(dev["scales"], [scales["V1"], scales["V2"]]), "L333 scales changed")
            nrmse = np.sqrt(np.mean(((target - dev["q50"]) / dev["scales"]) ** 2))
            require(abs(nrmse - frame["validation"]["combined_normalized_rmse"]) < 1e-5,
                    f"{seed}: dev prediction does not replay checkpoint validation")
            factors = gradient_posterior_factors(dev["gradient"], bank[:budget], prior_precision=1.,
                                                  observation_noise=np.eye(2))
            rows.extend(contrast_rows(table, dev, target, factors, seed, budget, receipt["checkpoint_sha256"]))
            per_state.append(receipt | {"budget": budget, "bank_sha256": bank_hash,
                                        "L_order_sha256": frame["labeled_ids_hash"],
                                        "U_order_sha256": frame["pool_ids_hash"],
                                        "replayed_dev_nrmse": nrmse,
                                        "archived_dev_nrmse": frame["validation"]["combined_normalized_rmse"]})
            fits[budget] = dev["gradient"]
        for endpoint in range(2):
            a, b = fits[333][:, endpoint], fits[525][:, endpoint]
            dot = (a * b).sum(axis=1)
            norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            valid = norms > 0
            kernels = [block @ block.T for block in (a, b)]
            lower = np.tril_indices(len(a), k=-1)
            alignment = np.vdot(*kernels) / np.prod([np.linalg.norm(item) for item in kernels])
            stability.append({"seed": seed, "endpoint": f"V{endpoint+1}",
                              "dev_rows": len(a), "nonzero_gradient_rows": int(valid.sum()),
                              "median_row_cosine": np.median(dot[valid] / norms[valid]),
                              "uncentered_gram_alignment": alignment,
                              "offdiagonal_gram_spearman": spearmanr(kernels[0][lower], kernels[1][lower]).statistic})
    pairs = pd.DataFrame(rows)
    pairs["quadrant"] = label_quadrants(pairs)
    summary = summarize(pairs)
    output = STUDY / "results"
    pairs.to_csv(output / "physical_dev_contrasts.csv", index=False)
    summary.to_csv(output / "physical_dev_contrast_summary.csv", index=False)
    pd.DataFrame(stability).to_csv(output / "physical_dev_gradient_stability.csv", index=False)
    manifest = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "states": per_state, "physical_keys": PHYSICAL_KEYS, "expected_states": len(SEEDS) * 2,
        "pair_endpoints": len(pairs), "wall_seconds": time.perf_counter() - start,
        "reconstruction_wall_seconds_total": sum(state["wall_seconds"] for state in per_state),
        "dev_target_requests": len(SEEDS), "dev_target_rows_across_requests": len(SEEDS) * 416,
        "source_labels_read_from_pool": 0, "test_truth_access_count": 0, "new_fits": 0, "new_api_calls": 0,
    }
    (output / "physical_response_receipt.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plots(pairs, summary, STUDY / "figures")
    print(f"Verified {len(per_state)} states and {len(pairs)} strict pair endpoints.")


if __name__ == "__main__":
    main()
