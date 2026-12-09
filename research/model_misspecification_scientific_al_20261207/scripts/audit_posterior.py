"""Replay L333 R0–R3 on the development split and reaggregate archived diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.linalg import cho_solve, solve_triangular
from scipy.stats import norm, spearmanr
import sklearn
from sklearn.model_selection import GroupKFold

from audit_trajectories import OUT, ROOT, SEEDS, SPLITS, V2, V4, CANONICAL, DIGESTS, checked_read, save

sys.path.insert(0, str(ROOT))
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, ids_hash, stable_hash
from studies.active_learning.numerical_al_v2_20261127.posterior import gradient_posterior_factors

BANK_ROOT = ROOT / "research/purellm_protocol_value_audit_20261205/cpu_jacobians"
R0_SCENARIO = "stage_a_raw_no_rms"


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def read_bank(seed):
    path = BANK_ROOT / f"seed_{seed}.tar.gz"
    raw = path.read_bytes()
    DIGESTS[str(path.relative_to(ROOT))] = sha256(raw)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as pack:
        prefix = f"seed_{seed}/gradient_bank"
        receipt = json.load(pack.extractfile(prefix + ".receipt.json"))
        values = pack.extractfile(prefix + ".npy").read()
    if sha256(values) != receipt["bank_sha256"]:
        raise ValueError(f"gradient bank hash mismatch for seed {seed}")
    return np.load(io.BytesIO(values), allow_pickle=False), receipt


def log_nll(error, covariance):
    signs, logdet = np.linalg.slogdet(covariance)
    if not np.all(signs == 1):
        raise ArithmeticError("nonpositive covariance")
    solved = np.linalg.solve(covariance, error[..., None])[..., 0]
    return (2*np.log(2*np.pi) + logdet + (error * solved).sum(axis=1)) / 2


def cross_row(factor, residual, noise, groups):
    dimension = factor.shape[-1]
    updated = residual.copy()
    bias_only = residual.copy()
    factors = np.empty_like(factor)
    fold_number = np.empty(len(residual), dtype=int)
    noise_root = np.linalg.cholesky(noise)
    common_prior = np.eye(dimension)
    for fold, (train, test) in enumerate(GroupKFold(5).split(factor, groups=groups)):
        if set(groups[train]).intersection(groups[test]):
            raise ValueError("cross-row fold split a molecule")
        design = solve_triangular(
            noise_root, factor[train].transpose(1, 0, 2).reshape(2, -1), lower=True
        ).reshape(2, len(train), dimension).transpose(1, 0, 2).reshape(-1, dimension)
        whitened_error = solve_triangular(noise_root, residual[train].T, lower=True).T.reshape(-1)
        root = np.linalg.cholesky(common_prior + design.T @ design)
        mean_update = cho_solve((root, True), design.T @ whitened_error)
        updated[test] -= factor[test] @ mean_update
        bias_only[test] -= residual[train].mean(axis=0)
        factors[test] = solve_triangular(
            root, factor[test].reshape(-1, dimension).T, lower=True
        ).T.reshape(-1, 2, dimension)
        fold_number[test] = fold
    return updated, bias_only, factors @ factors.swapaxes(-1, -2) + noise, fold_number


def summarize_archives():
    early = checked_read(V2 / "frozen_results/gradient_qualification_marginal.csv").assign(labels=333, origin="common_L333")
    late = checked_read(V2 / "late_posteriors/development_marginal.csv").query("posterior == 'gradient'").assign(origin="random_origin")
    marginal = pd.concat([early, late], ignore_index=True)
    joint_early = checked_read(V2 / "frozen_results/gradient_qualification_development_joint.csv").assign(labels=333, origin="common_L333")
    joint_late = checked_read(V2 / "late_posteriors/development_folds_joint.csv").query("posterior == 'gradient'").assign(origin="random_origin")
    joint = pd.concat([joint_early, joint_late], ignore_index=True)
    folds_early = checked_read(V2 / "frozen_results/gradient_qualification_development_folds.csv").assign(labels=333, origin="common_L333")
    folds_late = checked_read(V2 / "late_posteriors/development_folds.csv").query("posterior == 'gradient'").assign(origin="random_origin")
    folds = pd.concat([folds_early, folds_late], ignore_index=True)
    folds["conditioning_rmse_gain"] = folds.rmse_standardized - folds.cross_row_conditioned_rmse
    joint["conditioning_joint_nll_gain"] = joint.joint_nll_unit_noise - joint.joint_nll_cross_row_conditioned
    save(marginal, "posterior_archived_marginal_by_seed.csv")
    save(joint, "posterior_archived_joint_by_seed.csv")
    save(folds, "posterior_archived_cross_row_by_seed.csv")
    sketch = checked_read(V2 / "frozen_results/gradient_approximation.csv")
    sketch = sketch[sketch.geometry.eq("standardized_endpoints")]
    save(sketch, "posterior_sketch_exact_comparison.csv")
    sensitivity = checked_read(V4 / "diagnostics/frozen_posterior.csv")
    fields = ["source_method", "seed", "budget", "noise", "matrix", "condition_number", "overlap_r0",
              "singleton_spearman_r0", "noise_audit.shrinkage_alpha"]
    assert len(sensitivity) == 5 * 2 * 4
    save(sensitivity[fields], "posterior_noise_sensitivity_archived.csv")
    return marginal, joint, sensitivity


def replay_seed(seed, dev_root, sensitivity, budget=333, packet=None):
    label_bank, bank_receipt = read_bank(seed)
    partition = checked_read(SPLITS / f"row_seed_{seed}.csv")
    scales = np.array([bank_receipt["endpoint_scales"][e] for e in ("V1", "V2")])
    if budget == 333:
        for role, key in [("l0", "ordered_labeled_ids_sha256"), ("u0", "ordered_pool_ids_sha256")]:
            if stable_hash(partition.loc[partition.role.eq(role), "sample_id"].tolist()) != bank_receipt[key]:
                raise ValueError(f"archived bank does not match canonical {role} order")
    else:
        from physical_response import archived_l525

        label_bank, indices, fit_receipt, bank_digest = archived_l525(seed, packet)
        folder = packet / f"seed_{seed}/numerical"
        DIGESTS[str(folder / "gradient_bank.npy")] = bank_digest
        for name in ["labeled_indices.npy", "unlabeled_indices.npy", "v4_fit_receipt.json", "v3_selection_receipt.json"]:
            bind_path = folder / name
            DIGESTS[str(bind_path)] = sha256(bind_path.read_bytes())
        outer = partition[partition.role.isin(["l0", "u0"])].set_index("canonical_index")
        labeled_ids, pool_ids = [outer.loc[part, "sample_id"].tolist() for part in indices]
        if (set(indices[0]).intersection(indices[1]) or
                set(np.concatenate(indices)) != set(outer.index) or
                stable_hash(labeled_ids) != fit_receipt["labeled_ids_hash"] or
                stable_hash(pool_ids) != fit_receipt["pool_ids_hash"]):
            raise ValueError(f"L525 indices do not match frozen pool membership and order: {seed}")
        bank_receipt = fit_receipt["fit"]
    validation = partition.loc[partition.role.eq("validation")]
    path = dev_root / f"seed_{seed}.npz"
    raw = path.read_bytes()
    dev_receipt = json.loads((dev_root / f"seed_{seed}.json").read_text())
    DIGESTS[str(path)] = sha256(raw)
    if (dev_receipt["sha256"] != DIGESTS[str(path)] or
            bank_receipt["checkpoint_sha256"] != dev_receipt["checkpoint_sha256"] or
            dev_receipt["checkpoint_state_hash"] != bank_receipt["checkpoint_state_hash"]):
        raise ValueError(f"incompatible reference bank for seed {seed}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as dev:
        if (not np.array_equal(dev["indices"], validation.canonical_index.to_numpy()) or
                not np.array_equal(dev["ids"], validation.sample_id.to_numpy()) or
                not np.array_equal(dev["scales"], scales)):
            raise ValueError(f"misaligned development gradient support for seed {seed}")
        reference = dev["gradient"]
        q50 = dev["q50"].astype(float)
    ids = validation.sample_id.tolist()
    if stable_hash(ids) != dev_receipt["ids_hash"] and ids_hash(ids) != dev_receipt["ids_hash"]:
        raise ValueError(f"development ID digest mismatch for seed {seed}")
    store = RestrictedLabelStore(CANONICAL, partition)
    truth = store.reveal(ids, "initial_fit").astype(float)
    if store.audit[0]["roles"] != "validation":
        raise ValueError("posterior qualification may only use development observations")
    residual = (truth - q50) / scales
    groups = validation.canonical_smiles.to_numpy()
    records, points, joints = [], [], []
    noise_rows = sensitivity[(sensitivity.seed.eq(seed)) & sensitivity.budget.eq(333)]
    if budget > 333:
        noise_rows = noise_rows[noise_rows.noise.eq("R0")]
    for row in noise_rows.itertuples():
        noise = np.array(json.loads(row.matrix))
        factor = gradient_posterior_factors(reference, label_bank[:budget], prior_precision=1, observation_noise=noise)
        latent = factor @ factor.swapaxes(-1, -2)
        covariance = latent + noise
        conditioned_residual, bias_residual, conditioned_covariance, fold = cross_row(factor, residual, noise, groups)
        joint_nll = log_nll(residual, covariance)
        joint_nll_conditioned = log_nll(conditioned_residual, conditioned_covariance)
        identity = dict(seed=seed, budget=budget, noise=row.noise, checkpoint_sha256=bank_receipt["checkpoint_sha256"])
        joints.append({**identity,
                       "n": len(ids), "joint_nll": joint_nll.mean(),
                       "cross_row_joint_nll": joint_nll_conditioned.mean(),
                       "residual_correlation_V1_V2": np.corrcoef(residual.T)[0, 1],
                       "mean_predictive_cross_output_covariance": covariance[:, 0, 1].mean()})
        for idx, endpoint in enumerate(("V1", "V2")):
            error = residual[:, idx]
            var = covariance[:, idx, idx]
            latent_var = latent[:, idx, idx]
            width80 = 2*norm.ppf(.9)*np.sqrt(var)
            width95 = 2*norm.ppf(.975)*np.sqrt(var)
            covered80 = np.abs(error) <= width80/2
            covered95 = np.abs(error) <= width95/2
            nll = 0.5*(np.log(2*np.pi*var) + error**2/var)
            conditioned_error = conditioned_residual[:, idx]
            conditioned_var = conditioned_covariance[:, idx, idx]
            conditioned_nll = 0.5*(np.log(2*np.pi*conditioned_var) + conditioned_error**2/conditioned_var)
            records.append({**identity, "endpoint": endpoint, "n": len(ids),
                            "coverage80": covered80.mean(), "coverage95": covered95.mean(),
                            "mean_width80_ml": width80.mean()*scales[idx],
                            "mean_width95_ml": width95.mean()*scales[idx],
                            "nll": nll.mean(), "cross_row_nll": conditioned_nll.mean(),
                            "rmse": np.sqrt(np.mean(error**2)),
                            "cross_row_rmse": np.sqrt(np.mean(conditioned_error**2)),
                            "bias_only_rmse": np.sqrt(np.mean(bias_residual[:, idx]**2)),
                            "spearman_latent_vs_abs_error": spearmanr(latent_var, np.abs(error)).statistic,
                            "spearman_prediction_size_vs_abs_error": spearmanr(np.abs(q50[:, idx]), np.abs(error)).statistic})
            points.append(pd.DataFrame({**identity, "endpoint": endpoint, "sample_id": ids, "fold": fold,
                                        "q50_ml": q50[:, idx], "residual_ml": error*scales[idx],
                                        "R_latent_variance": latent_var, "R_predictive_variance": var,
                                        "width80_ml": width80*scales[idx], "width95_ml": width95*scales[idx],
                                        "covered80": covered80, "covered95": covered95, "nll": nll,
                                        "cross_row_residual_ml": conditioned_error*scales[idx],
                                        "cross_row_nll": conditioned_nll,
                                        "joint_nll": joint_nll, "cross_row_joint_nll": joint_nll_conditioned}))
    return records, joints, points, store.audit[0]


def plot(archived, new, joints):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "semibold", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), constrained_layout=True)
    for endpoint, color in [("V1", "#26707B"), ("V2", "#9A3A5B")]:
        rows = archived[archived.endpoint.eq(endpoint) & archived.scenario.eq(R0_SCENARIO)]
        means = rows.groupby("labels").coverage80.mean()
        axes[0].scatter(rows.labels, rows.coverage80, color=color, alpha=.25, s=13)
        axes[0].plot(means.index, means, marker="o", color=color, lw=1.3, label=endpoint)
    axes[0].axhline(.8, color="0.35", lw=.8, ls="--")
    axes[0].set(title="A   Archived R0 calibration", xlabel="Labels", ylabel="Coverage, nominal 80% interval",
                ylim=(.78, 1.02), xticks=[333, 525, 813, 1005])
    axes[0].legend(frameon=False)
    for seed, color in zip(SEEDS, ["#546685", "#30868A", "#B4884F", "#6E5773", "#C06F58"]):
        for endpoint, marker in [("V1", "o"), ("V2", "^")]:
            rows = new[new.seed.eq(seed) & new.endpoint.eq(endpoint)].sort_values("noise")
            axes[1].plot(rows.mean_width80_ml, rows.coverage80, lw=.7, alpha=.45, color=color)
            axes[1].scatter(rows.mean_width80_ml, rows.coverage80, marker=marker, s=22,
                            c=[color if name == "R0" else "white" for name in rows.noise],
                            edgecolors=color, linewidths=.8)
    axes[1].axhline(.8, color="0.35", lw=.8, ls="--")
    axes[1].set(title="B   L333 noise sensitivity", xlabel="Mean 80% interval width (mL)", ylabel="Empirical coverage")
    r = joints.assign(gain=joints.joint_nll-joints.cross_row_joint_nll)
    for i, (noise, table) in enumerate(r.groupby("noise")):
        axes[2].scatter(i + np.linspace(-.1, .1, len(table)), table.gain, color="#26707B", s=18)
        axes[2].plot([i-.16, i+.16], [table.gain.mean()]*2, color="#1D4850", lw=2)
    axes[2].axhline(0, color="0.35", lw=.8, ls="--")
    axes[2].set(title="C   L333 cross-row conditioning", ylabel="Joint NLL reduction (nat/row)",
                xticks=range(4), xticklabels=["R0", "R1", "R2", "R3"])
    for axis in axes:
        axis.yaxis.grid(True, alpha=.16)
        axis.set_axisbelow(True)
    for suffix in ["png", "pdf"]:
        fig.savefig(OUT / "figures" / f"posterior_reassessment.{suffix}", dpi=275)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-gradient-root", required=True, type=Path)
    parser.add_argument("--l525-dev-gradient-root", type=Path)
    parser.add_argument("--l525-packet-root", type=Path)
    args = parser.parse_args()
    if bool(args.l525_dev_gradient_root) != bool(args.l525_packet_root):
        parser.error("L525 requires both the development-gradient root and archive packet")
    started = time.perf_counter()
    archived, _, sensitivity = summarize_archives()
    records, joints, points, audits = [], [], [], []
    for seed in SEEDS:
        metrics, joint, rows, audit = replay_seed(seed, args.dev_gradient_root, sensitivity)
        records.extend(metrics)
        joints.extend(joint)
        points.extend(rows)
        audits.append(dict(seed=seed, budget=333, **audit))
    marginal, joint = pd.DataFrame(records), pd.DataFrame(joints)
    historical_R0 = archived[archived.scenario.eq(R0_SCENARIO) & archived.labels.eq(333)]
    parity = marginal[marginal.noise.eq("R0")].merge(
        historical_R0, on=["seed", "endpoint"], validate="one_to_one",
        suffixes=("_replay", "_archive"),
    )
    if len(parity) != 10:
        raise ValueError("missing archived L333 probability parity rows")
    parity_max_difference = {
        key: float((parity[f"{key}_replay"]-parity[f"{key}_archive"]).abs().max())
        for key in ["coverage80", "coverage95", "rmse", "nll"]
    }
    if max(parity_max_difference.values()) > 1e-7:
        raise ValueError(f"L333 R0 archived probability parity differs: {parity_max_difference}")
    save(marginal, "posterior_L333_marginal_by_seed.csv")
    save(joint, "posterior_L333_joint_by_seed.csv")
    point_table = pd.concat(points, ignore_index=True)
    save(point_table, "posterior_L333_per_development_row.csv")
    plot(archived, marginal, joint)
    late_count = 0
    if args.l525_dev_gradient_root:
        later = [replay_seed(seed, args.l525_dev_gradient_root, sensitivity, 525, args.l525_packet_root) for seed in SEEDS]
        late_marginal, late_joint, late_rows, late_audit = zip(*later)
        save(pd.DataFrame(sum(late_marginal, [])), "posterior_IVR_L525_marginal_by_seed.csv")
        save(pd.DataFrame(sum(late_joint, [])), "posterior_IVR_L525_joint_by_seed.csv")
        late_points = pd.concat(sum(late_rows, []), ignore_index=True)
        save(late_points, "posterior_IVR_L525_per_development_row.csv")
        audits.extend(dict(seed=seed, budget=525, **audit) for seed, audit in zip(SEEDS, late_audit))
        late_count = len(late_points)
    DIGESTS[str(CANONICAL.relative_to(ROOT))] = sha256(CANONICAL.read_bytes())
    (OUT / "results/posterior_reassessment_receipt.json").write_text(json.dumps(dict(
        inputs_sha256=DIGESTS, cpu_wall_seconds=time.perf_counter()-started, validation_reveals=audits,
        states=5*(1+bool(late_count)), noise_scenarios=4, development_rows=5*416*(1+bool(late_count)), model_fits=0, paid_api_calls=0, test_label_reads=0,
        score_rows=len(point_table)+late_count, posterior_decision="exploratory_development_reused",
        r0_L333_archive_parity_max_abs_difference=parity_max_difference,
        software={"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                  "scipy": scipy.__version__, "sklearn": sklearn.__version__},

    ), indent=2)+"\n")


if __name__ == "__main__":
    main()
