"""Replay real L333 K=3 covariance, selectors, and reused-development checks."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tarfile
import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr
from sklearn.model_selection import GroupKFold

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file

from .posterior import (
    ensemble_factors, factor_diagnostics, gaussian_epig_scores, gradient_posterior_factors,
    latent_blr, posterior_ivr, qbc_scores,
)

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
CONFIG = json.loads((STUDY / "FROZEN_CONFIG.json").read_text())
SETUP = json.loads((STUDY / "ENSEMBLE_DIAGNOSTIC_CONFIG.json").read_text())
SPLITS = ROOT / "studies/active_learning/qgeognn_v2_row_sequential_b32/splits"
ARCHIVES = ROOT / "reports/eit_cuda_three_methods_20261124/archives"
RISK = CONFIG["acquisition"]["endpoint_weights_on_standardized_q50"]
BASE_NOISE = np.asarray(CONFIG["acquisition"]["observation_noise_standardized"], dtype=float)
BATCH_SIZE = CONFIG["stage_a"]["batch_size"]


def _read_json(path):
    return json.loads(path.read_text())


def _load_state(capture_root, seed):
    directory = capture_root / f"seed_{seed}_round_00"
    receipt = _read_json(directory / "receipt.json")
    data = directory / "arrays.npz"
    splits = _read_json(SPLITS / "split_manifest.json")
    split_hash = next(x["sha256"] for x in splits["splits"] if int(x["outer_seed"]) == seed)
    if (
        receipt["seed"] != seed or receipt["source_round"] != 0 or receipt["labels"] != 333
        or receipt["test_truth_access_count"] != 0 or receipt["arrays_sha256"] != sha256_file(data)
        or receipt["source_data_sha256"] != CONFIG["source_sha256"]
        or receipt["graph_cache_sha256"] != CONFIG["graph_cache_sha256"]
        or len(receipt["member_checkpoint_sha256"]) != 3
    ):
        raise RuntimeError("capture receipt mismatch")
    split = SPLITS / f"row_seed_{seed}.csv"
    if sha256_file(split) != split_hash:
        raise RuntimeError("frozen split artifact hash mismatch")
    partition = pd.read_csv(split).set_index("canonical_index")
    with np.load(data, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in (
            "labeled", "pool", "validation", "l0_truth", "validation_truth", "predictions",
            "latent", "validation_latent",
        )}
    sampled = {}
    for key, suffix in (("labeled", "L_t"), ("pool", "U_t")):
        values = partition.loc[arrays[key], "sample_id"].astype(str).tolist()
        if ids_hash(values) != receipt[f"{suffix}_ids_hash"] or stable_hash(values) != receipt[f"ordered_{suffix}_hash"]:
            raise RuntimeError("capture index order does not match frozen IDs")
        sampled[key] = values
    if set(partition.loc[arrays["validation"], "role"]) != {"validation"}:
        raise RuntimeError("capture validation rows escaped the frozen development role")
    if (
        len(arrays["pool"]) != receipt["pool_rows"]
        or len(np.unique(np.r_[arrays["pool"], arrays["labeled"], arrays["validation"]]))
        != len(arrays["pool"]) + len(arrays["labeled"]) + len(arrays["validation"])
    ):
        raise RuntimeError("capture rows overlap or differ in count")
    groups = partition.loc[arrays["validation"], "canonical_smiles"].astype(str).to_numpy()
    return arrays, receipt, np.asarray(sampled["pool"]), groups


def _historical_member_and_batch(seed, receipt, pool, predictions):
    name = f"hybrid-{seed}.tar.gz"
    path = ARCHIVES / name
    expected = next(x["sha256"] for x in _read_json(ARCHIVES / "MANIFEST.json")["archives"] if x["file"] == name)
    if sha256_file(path) != expected:
        raise RuntimeError("Hybrid archive manifest mismatch")
    prefix = f"raw_results/trajectories/hybrid-{seed}/rounds/hybrid/round_00/"
    positions = {value: position for position, value in enumerate(pool)}
    with tarfile.open(path) as archive:
        def fetch(relative, expected_hash=None):
            member = archive.extractfile(prefix + relative)
            if member is None:
                raise FileNotFoundError(relative)
            data = member.read()
            if expected_hash is not None and hashlib.sha256(data).hexdigest() != expected_hash:
                raise RuntimeError(f"historical file hash mismatch: {relative}")
            return data

        round_contract = json.loads(fetch("contract.json"))
        acquisition = json.loads(fetch(
            "acquisition_artifacts/contract.json", round_contract["files"]["acquisition_artifacts/contract.json"]
        ))
        if (
            round_contract["checkpoint_sha256"] != receipt["source_checkpoint_sha256"]
            or acquisition["input"]["L_t_ids_hash"] != receipt["L_t_ids_hash"]
            or acquisition["input"]["U_t_ids_hash"] != receipt["U_t_ids_hash"]
        ):
            raise RuntimeError("historical Hybrid is not on the current anchor")
        records = []
        for member in range(3):
            parent = f"acquisition_artifacts/ensemble_member_{member}/" if member else "model/"
            files = acquisition["files"] if member else round_contract["files"]
            relative = parent + "fit_audit.json"
            audit = json.loads(fetch(relative, files[relative]))
            if (
                audit["checkpoint_sha256"] != receipt["member_checkpoint_sha256"][member]
                or audit["train_ids_hash"] != receipt["L_t_ids_hash"]
                or audit["test_labels_used_for_fit_or_checkpoint_selection"]
            ):
                raise RuntimeError("historical ensemble member receipt mismatch")
            relative = parent + "predictions.csv.gz"
            discrepancy = None
            if member:
                stored = pd.read_csv(BytesIO(fetch(relative, files[relative])), compression="gzip")
                ordered = stored.set_index("sample_id").loc[pool, ["V1_q50", "V2_q50"]].to_numpy()
                replay = predictions[member, :len(pool)]
                if replay.shape != ordered.shape:
                    raise RuntimeError("historical prediction row shape mismatch")
                discrepancy = np.abs(replay - ordered)
            records.append({
                "seed": seed, "member": member, "cuda_fit_seconds": audit["training_seconds"],
                "epochs_run": audit["epochs_run"], "best_epoch": audit["best_epoch"],
                "init_seed": audit["initialization_seed"], "checkpoint_sha256": audit["checkpoint_sha256"],
                "checkpoint_state_hash": audit["checkpoint_state_hash"],
                "archive_predictions_sha256": files[relative],
                "capture_arrays_sha256": receipt["arrays_sha256"],
                "historical_prediction_role": "L333 anchor candidates" if member else "test predictions, unused",
                "cpu_q50_replay_mae_raw": float(discrepancy.mean()) if member else None,
                "cpu_q50_replay_abs_max_raw": float(discrepancy.max()) if member else None,
            })
        historical = {}
        for key, filename, position_field in (
            ("selection", "selected_next_batch.csv", "previous_U_t_position"),
            ("shortlist", "shortlist.csv", "pool_position"),
        ):
            relative = "acquisition_artifacts/" + filename
            stored = pd.read_csv(BytesIO(fetch(relative, acquisition["files"][relative])))
            historical[key] = np.asarray([positions[str(value)] for value in stored.sample_id])
            if not np.array_equal(historical[key], stored[position_field].to_numpy()):
                raise RuntimeError("historical selection candidate position drift")
        return records, historical


def _corr(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def _gaussian_nll(squared, variance):
    return 0.5 * (np.log(2 * np.pi * variance) + squared / variance)


def _joint_nll(residual, covariance):
    root = np.linalg.cholesky(covariance)
    z = np.linalg.solve(root, residual[..., None]).squeeze(-1)
    return np.log(2 * np.pi) + np.log(np.diagonal(root, axis1=1, axis2=2)).sum(axis=1) + (z ** 2).sum(axis=1) / 2


def _variance_model(train_features, test_features, squared):
    floor = SETUP["nll_variance_floor"]
    if not train_features.shape[1]:
        return np.full(len(test_features), max(float(np.mean(squared)), floor))
    center = train_features.mean(axis=0)
    scale = np.maximum(train_features.std(axis=0), floor)
    x = np.c_[np.ones(len(train_features)), (train_features - center) / scale]
    test = np.c_[np.ones(len(test_features)), (test_features - center) / scale]

    def objective(beta):
        z = x @ beta
        fraction = squared * np.exp(-z)
        penalty = 0.0001 * np.square(beta[1:]).sum()
        derivative = 0.5 * ((1 - fraction) @ x) / len(squared)
        derivative[1:] += 0.0002 * beta[1:]
        return 0.5 * np.mean(z + fraction) + penalty, derivative

    estimate = minimize(
        objective, x0=np.r_[np.log(max(float(np.mean(squared)), floor)), np.zeros(x.shape[1] - 1)],
        method="L-BFGS-B", jac=True, bounds=[(-18, 18)] + [(-6, 6)] * (x.shape[1] - 1),
    )
    if not estimate.success:
        raise RuntimeError(f"development variance control failed: {estimate.message}")
    return np.maximum(np.exp(np.clip(test @ estimate.x, -18, 18)), floor)


def _dev_checks(seed, model, mean, factors, truth, groups):
    residual = truth - mean
    covariance = BASE_NOISE + factors @ factors.swapaxes(-1, -2)
    latent_variance = np.square(factors).sum(axis=-1)
    variance = np.diagonal(covariance, axis1=1, axis2=2)
    corrected = residual.copy()
    bias_corrected = residual.copy()
    conditioned_covariance = covariance.copy()
    baseline_var = np.empty((*residual.shape, 3))
    features_size = np.log1p(np.abs(mean))
    folds = list(GroupKFold(n_splits=5).split(mean, groups=groups))
    noise_root = np.linalg.cholesky(BASE_NOISE)
    dimension = factors.shape[-1]
    for train, test in folds:
        if set(groups[train]) & set(groups[test]):
            raise RuntimeError("molecule crosses diagnostic fold")
        design = np.linalg.solve(noise_root, factors[train]).reshape(-1, dimension)
        centered = np.linalg.solve(noise_root, residual[train, :, None]).reshape(-1)
        root = np.linalg.cholesky(np.eye(dimension) + design.T @ design)
        update = cho_solve((root, True), design.T @ centered)
        corrected[test] -= factors[test] @ update
        bias_corrected[test] -= residual[train].mean(axis=0)
        posterior = gradient_posterior_factors(
            factors[test], factors[train], prior_precision=1.0, observation_noise=BASE_NOISE
        )
        conditioned_covariance[test] = BASE_NOISE + posterior @ posterior.swapaxes(-1, -2)
        for e in range(2):
            variance_scale = max(float(np.mean(latent_variance[train, e])), SETUP["nll_variance_floor"])
            design = np.c_[features_size[:, e], np.log1p(latent_variance[:, e] / variance_scale)]
            for j in range(3):
                baseline_var[test, e, j] = _variance_model(
                    design[train, :j], design[test, :j], np.square(residual[train, e])
                )
    unit_80 = norm.ppf(0.9)
    by_endpoint = []
    for e in range(2):
        squared = np.square(residual[:, e])
        by_endpoint.append({
            "seed": seed, "model": model, "endpoint": f"V{e + 1}", "rows": len(truth),
            "smiles_groups": len(set(groups)), "rmse_standardized": float(np.sqrt(squared.mean())),
            "mean_latent_variance": float(latent_variance[:, e].mean()),
            "mean_predictive_variance_unit_noise": float(variance[:, e].mean()),
            "coverage80_unit_noise": float(np.mean(np.abs(residual[:, e]) <= unit_80 * np.sqrt(variance[:, e]))),
            "nll_unit_noise": float(_gaussian_nll(squared, variance[:, e]).mean()),
            "nll_cv_homoscedastic": float(_gaussian_nll(squared, baseline_var[:, e, 0]).mean()),
            "nll_cv_prediction_size": float(_gaussian_nll(squared, baseline_var[:, e, 1]).mean()),
            "nll_cv_size_plus_latent_variance": float(_gaussian_nll(squared, baseline_var[:, e, 2]).mean()),
            "spearman_latent_variance_abs_error": _corr(latent_variance[:, e], np.abs(residual[:, e])),
            "spearman_prediction_size_abs_error": _corr(np.abs(mean[:, e]), np.abs(residual[:, e])),
            "cross_row_conditioned_rmse": float(np.sqrt(np.square(corrected[:, e]).mean())),
            "cross_row_constant_bias_rmse": float(np.sqrt(np.square(bias_corrected[:, e]).mean())),
            "cross_row_conditioned_nll": float(_gaussian_nll(
                np.square(corrected[:, e]), conditioned_covariance[:, e, e]
            ).mean()),
            "qualification": "EXPLORATORY_VALIDATION_REUSED",
        })
    joint = {
        "seed": seed, "model": model, "joint_nll_unit_noise": float(_joint_nll(residual, covariance).mean()),
        "joint_nll_cross_row_conditioned": float(_joint_nll(corrected, conditioned_covariance).mean()),
        "cross_output_residual_covariance": float(np.cov(residual, rowvar=False)[0, 1]),
        "cross_output_predicted_covariance": float(covariance[:, 0, 1].mean()),
        "cross_output_residual_correlation": float(np.corrcoef(residual, rowvar=False)[0, 1]),
        "qualification": "EXPLORATORY_VALIDATION_REUSED",
    }
    return by_endpoint, joint


def _pool_cross_row(seed, factors):
    rng = np.random.default_rng(seed + SETUP["covariance_pair_seed_offset"])
    first = rng.integers(len(factors), size=SETUP["covariance_pairs"])
    second = (first + rng.integers(1, len(factors), size=len(first))) % len(factors)
    left, right = factors[first], factors[second]
    cross = left @ right.swapaxes(-1, -2)
    scale = np.linalg.norm(left, axis=-1)[..., :, None] * np.linalg.norm(right, axis=-1)[..., None, :]
    corr = np.divide(cross, scale, where=scale > 0, out=np.zeros_like(cross))
    return {
        "cross_row_pairs": len(first),
        "cross_row_nonzero_endpoint_pairs": int(np.sum(scale > 0)),
        "cross_row_mean_absolute_correlation": float(np.mean(np.abs(corr[scale > 0]))) if np.any(scale > 0) else None,
        "cross_row_same_endpoint_signed_v1": float(corr[:, 0, 0].mean()),
        "cross_row_same_endpoint_signed_v2": float(corr[:, 1, 1].mean()),
    }


def _top(scores):
    return np.argsort(-scores, kind="stable")[:BATCH_SIZE]


def _selection(seed, receipt, pool_ids, factors, historical):
    rng = np.random.default_rng(seed + SETUP["epig_reference_seed_offset"])
    sampled = np.sort(rng.choice(len(factors), SETUP["epig_reference_size"], replace=False))
    noise = BASE_NOISE
    qbc = qbc_scores(factors, risk_weights=RISK)
    epig = gaussian_epig_scores(factors, factors[sampled], observation_noise=noise)
    result = posterior_ivr(factors, factors, BATCH_SIZE, observation_noise=noise, risk_weights=RISK)
    shortlist = historical["shortlist"]
    limited = posterior_ivr(factors[shortlist], factors, BATCH_SIZE, observation_noise=noise, risk_weights=RISK)
    batches = {
        "qbc32": _top(qbc), "ensemble_ivr32": np.asarray(result["selected_candidate_positions"]),
        "gaussian_epig_singleton_top32": _top(epig), "historical_cuda_hybrid32": historical["selection"],
        "ensemble_ivr32_historical_shortlist": shortlist[limited["selected_candidate_positions"]],
    }
    frame = pd.DataFrame({
        "seed": seed, "pool_position": np.arange(len(factors)), "sample_id": pool_ids,
        "qbc": qbc, "ivr_singleton": result["initial_scores"], "gaussian_epig_singleton": epig,
        "historical_top25_shortlist": np.isin(np.arange(len(factors)), shortlist),
        "gaussian_epig_reference_row": np.isin(np.arange(len(factors)), sampled),
    })
    rows = []
    for method, selected in batches.items():
        replay = posterior_ivr(
            factors, factors, BATCH_SIZE, observation_noise=noise, risk_weights=RISK,
            selected_candidate_positions=selected,
        )
        audit = replay["audit"]
        ranks = pd.Series(np.arange(1, len(selected) + 1), index=selected)
        frame[f"{method}_rank"] = ranks.reindex(frame.index).astype("Int64")
        rows.append({
            "seed": seed, "method": method, "initial_risk": audit["initial_risk"],
            "residual_risk": audit["final_risk"],
            "reduction_fraction": 1 - audit["final_risk"] / audit["initial_risk"],
            "sum_singleton_ivr": float(result["initial_scores"][selected].sum()),
            "outside_historical_shortlist": int(np.count_nonzero(~np.isin(selected, shortlist))),
            "overlap_qbc32": len(set(selected) & set(batches["qbc32"])),
            "overlap_ensemble_ivr32": len(set(selected) & set(batches["ensemble_ivr32"])),
            "overlap_historical_hybrid32": len(set(selected) & set(batches["historical_cuda_hybrid32"])),
            "sealed_id_hash_for_this_diagnostic": stable_hash(pool_ids[selected].tolist()),
            "capture_arrays_sha256": receipt["arrays_sha256"],
        })
    sensitivity = []
    for noise_scale in SETUP["predictive_noise_variance_sensitivity"]:
        result_sensitivity = posterior_ivr(
            factors, factors, BATCH_SIZE, observation_noise=noise_scale * noise, risk_weights=RISK
        )
        audit = result_sensitivity["audit"]
        sensitivity.append({
            "seed": seed, "posterior": "empirical_ensemble_k3", "prior_precision": None,
            "noise_variance_scale": noise_scale, "initial_risk": audit["initial_risk"],
            "residual_risk": audit["final_risk"],
            "batch_overlap_standard": len(set(result_sensitivity["selected_candidate_positions"]) & set(
                batches["ensemble_ivr32"]
            )),
        })
    summary = {
        "seed": seed, "labels": 333, "reference_rows": len(factors), "epig_reference_rows": len(sampled),
        "epig_reference_id_hash": stable_hash(pool_ids[sampled].tolist()),
        "qbc_vs_ivr_singleton_spearman": _corr(qbc, result["initial_scores"]),
        "qbc_vs_epig_spearman": _corr(qbc, epig),
        "ivr_singleton_vs_epig_spearman": _corr(result["initial_scores"], epig),
        "qbc_cpu_top25_overlap_with_cuda_shortlist": len(set(np.argsort(-qbc)[:len(shortlist)]) & set(shortlist)),
        **_pool_cross_row(seed, factors),
    }
    return frame, rows, sensitivity, summary


def _blr(seed, arrays, scale):
    labeled, pool = len(arrays["labeled"]), len(arrays["pool"])
    latent = arrays["latent"].astype(float)
    center = latent[:labeled].mean(axis=0)
    rms = np.sqrt(np.square(latent[:labeled] - center).sum(axis=1).mean())
    if not np.isfinite(rms) or rms <= 0:
        raise RuntimeError("invalid L333 BLR latent RMS")
    latent = (latent - center) / rms
    validation = (arrays["validation_latent"] - center) / rms
    result = latent_blr(
        latent[:labeled], arrays["l0_truth"] / scale, np.r_[latent[labeled:], validation],
        prior_precision=1.0, observation_noise=BASE_NOISE,
    )
    pool_factors = result["latent_factors"][:pool]
    sensitivity = []
    for prior in SETUP["blr_prior_precision_sensitivity"]:
        varied = latent_blr(
            latent[:labeled], arrays["l0_truth"] / scale, latent[labeled:],
            prior_precision=prior, observation_noise=BASE_NOISE,
        )
        diagnostic = factor_diagnostics(varied["latent_factors"])
        sensitivity.append({
            "seed": seed, "posterior": "latent_blr", "prior_precision": prior,
            "noise_variance_scale": 1.0, "initial_risk": np.dot(
                diagnostic["mean_epistemic_variance"], RISK
            ), "residual_risk": None, "batch_overlap_standard": None,
        })
    return result["mean"][pool:], result["latent_factors"][pool:], pool_factors, sensitivity


def _plot(output, selection, development):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), layout="constrained")
    selected = pd.DataFrame(selection)
    choices = (
        ("historical_cuda_hybrid32", "Historical Hybrid", "#42607B"),
        ("qbc32", "QBC", "#638549"),
        ("ensemble_ivr32", "Ensemble-IVR", "#8A5038"),
        ("gaussian_epig_singleton_top32", "Gaussian EPIG", "#8E689C"),
    )
    offsets = np.arange(len(CONFIG["stage_a"]["seeds"]))
    for index, (key, label, color) in enumerate(choices):
        rows = selected.loc[selected.method == key]
        axes[0].scatter(offsets + (index - 1.5) * 0.15, 100 * rows.reduction_fraction, label=label, color=color)
    axes[0].set_title("Shared ensemble posterior")
    axes[0].set_xticks(offsets, CONFIG["stage_a"]["seeds"])
    axes[0].set_xlabel("Seed")
    axes[0].set_ylabel("Proxy risk reduced after B32 (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    development = pd.DataFrame(development)
    endpoints = development.loc[development.model.isin(("ensemble_k3_q50_mean", "frozen_encoder_latent_blr"))]
    for index, (key, label, color) in enumerate((
        ("ensemble_k3_q50_mean", "Ensemble V1", "#42607B"),
        ("ensemble_k3_q50_mean", "Ensemble V2", "#638549"),
        ("frozen_encoder_latent_blr", "Latent BLR V1", "#8A5038"),
        ("frozen_encoder_latent_blr", "Latent BLR V2", "#8E689C"),
    )):
        endpoint = f"V{index % 2 + 1}"
        rows = endpoints.loc[(endpoints.model == key) & (endpoints.endpoint == endpoint)]
        axes[1].scatter(offsets + (index - 1.5) * 0.15, 100 * rows.coverage80_unit_noise, label=label, color=color)
    axes[1].axhspan(75, 85, color="#E3E9EC", alpha=0.85)
    axes[1].set_title("Reused-validation coverage")
    axes[1].set_xticks(offsets, CONFIG["stage_a"]["seeds"])
    axes[1].set_xlabel("Seed")
    axes[1].set_ylabel("Nominal 80% interval coverage (%)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    for axis in axes:
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", color="#dbe0e3", linewidth=0.7)
        axis.set_axisbelow(True)
    destination = output / "proxy_risk_and_coverage.png"
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    records = {key: [] for key in (
        "members", "pool_scores", "selection", "sensitivity", "stability", "spectrum",
        "development_endpoints", "development_joint",
    )}
    captures = []
    for seed in CONFIG["stage_a"]["seeds"]:
        arrays, receipt, pool_ids, groups = _load_state(args.capture_root, seed)
        pool_size = len(pool_ids)
        raw = arrays["predictions"][:, :, [1, 4]].astype(float)
        scale = np.asarray([receipt["endpoint_scales"][endpoint] for endpoint in ("V1", "V2")])
        standardized = raw / scale
        truth = arrays["validation_truth"] / scale
        members, historical = _historical_member_and_batch(seed, receipt, pool_ids, raw)
        factors = ensemble_factors(standardized)
        pool, selection, sensitivity, summary = _selection(seed, receipt, pool_ids, factors[:pool_size], historical)
        for member in range(len(standardized)):
            for endpoint in range(2):
                pool[f"member_{member}_V{endpoint + 1}_q50_standardized"] = standardized[
                    member, :pool_size, endpoint
                ]
        mean_blr, validation_blr, pool_blr, sensitivity_blr = _blr(seed, arrays, scale)
        for name, mean, validation_factors, pool_factors in (
            ("ensemble_k3_q50_mean", standardized[:, pool_size:].mean(axis=0), factors[pool_size:], factors[:pool_size]),
            ("main_q50_ensemble_k3_covariance", standardized[0, pool_size:], factors[pool_size:], factors[:pool_size]),
            ("frozen_encoder_latent_blr", mean_blr, validation_blr, pool_blr),
        ):
            if name != "main_q50_ensemble_k3_covariance":
                diagnostics = factor_diagnostics(pool_factors)
                diagnostics["positive_eigenvalues"] = json.dumps(diagnostics["positive_eigenvalues"])
                diagnostics["mean_epistemic_variance"] = json.dumps(diagnostics["mean_epistemic_variance"])
                records["spectrum"].append({"seed": seed, "posterior": name, **diagnostics})
            endpoint, joint = _dev_checks(seed, name, mean, validation_factors, truth, groups)
            records["development_endpoints"].extend(endpoint)
            records["development_joint"].append(joint)
        records["members"].extend(members)
        records["selection"].extend(selection)
        records["sensitivity"].extend(sensitivity + sensitivity_blr)
        records["stability"].append(summary)
        records["pool_scores"].append(pool)
        captures.append(receipt)
        print(f"ensemble and latent BLR L333 seed {seed}", flush=True)
    outputs = {}
    for name, rows in records.items():
        destination = output / f"{name}.csv"
        df = pd.concat(rows, ignore_index=True) if name == "pool_scores" else pd.DataFrame(rows)
        df.to_csv(destination, index=False)
        outputs[destination.name] = sha256_file(destination)
    figure = _plot(output, records["selection"], records["development_endpoints"])
    outputs[figure.name] = sha256_file(figure)
    receipt = {
        "test_truth_accesses": 0, "unrevealed_pool_truth_accesses": 0,
        "new_qgeognn_fits": 0, "new_cuda_gpu_seconds": 0, "latent_blr_solves": 20,
        "diagnostic_cpu_elapsed_seconds": time.perf_counter() - started, "captures": captures,
        "qualification": "EXPLORATORY_REUSED_DEVELOPMENT", "artifact_sha256": outputs,
        "source_sha256": {name: sha256_file(STUDY / name) for name in (
            "FROZEN_CONFIG.json", "ENSEMBLE_DIAGNOSTIC_CONFIG.json", "ensemble_diagnostics.py", "posterior.py",
        )},
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
