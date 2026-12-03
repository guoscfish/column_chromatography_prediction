"""Residual noise candidates and exploratory probability diagnostics in L333 units."""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.stats import norm, spearmanr

from ..numerical_al_v2_20261127.posterior import _blocks, _noise, _precision_factor, _project


VARIANCE_FLOOR = 1e-8


def _endpoints(values, name, *, rows=None):
    result = np.asarray(values, dtype=np.float64)
    if (
        result.ndim != 2 or result.shape[1] != 2 or not len(result)
        or (rows is not None and len(result) != rows) or not np.isfinite(result).all()
    ):
        raise ValueError(f"{name} must be a finite nonempty rows x 2 array")
    return result


def _groups(values, rows):
    labels = np.asarray(values, dtype=object)
    if labels.shape != (rows,) or any(not isinstance(item, str) or not item for item in labels):
        raise ValueError("molecule_groups must have one nonempty string per row")
    return labels.astype(str)


def group_folds(molecule_groups, *, folds=5, seed=0):
    """Assign whole molecules to deterministically balanced, approximately equal row counts."""
    groups = _groups(molecule_groups, len(molecule_groups))
    names, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if (
        isinstance(folds, (bool, np.bool_)) or not isinstance(folds, (int, np.integer))
        or not 2 <= folds <= len(names)
    ):
        raise ValueError("folds must be between 2 and the number of distinct molecules")
    order = sorted(
        range(len(names)),
        key=lambda idx: (-counts[idx], hashlib.sha256(f"{seed}\0{names[idx]}".encode()).digest()),
    )
    loads = np.zeros(folds, dtype=np.intp)
    assignments = np.empty(len(names), dtype=np.intp)
    for group_index in order:
        fold = int(loads.argmin())
        assignments[group_index] = fold
        loads[fold] += counts[group_index]
    return assignments[inverse]


def grouped_ridge_oof(features, normalized_targets, molecule_groups, *, folds=5, seed=0, penalty=1.0):
    """Fit an exploratory ridge proxy on already revealed L, one held-out molecule fold at a time.

    Targets must already be in fixed L333 units. A label-independent input
    representation keeps the proxy fit group-held-out (conditional on the
    protocol's fixed target scales). A latent representation trained on all L
    includes held-out labels through the encoder and is exploratory only.
    """
    targets = _endpoints(normalized_targets, "normalized_targets")
    design = np.asarray(features, dtype=np.float64)
    if design.ndim != 2 or len(design) != len(targets) or not design.shape[1] or not np.isfinite(design).all():
        raise ValueError("features must be finite and row-aligned with normalized_targets")
    if not np.isscalar(penalty) or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("ridge penalty must be finite and strictly positive")
    groups = _groups(molecule_groups, len(targets))
    fold_ids = group_folds(groups, folds=folds, seed=seed)
    predictions = np.empty_like(targets)
    for fold in range(folds):
        held_out = fold_ids == fold
        train = design[~held_out]
        train_targets = targets[~held_out]
        center = train.mean(axis=0)
        scale = train.std(axis=0)
        scale[scale == 0] = 1.0
        train = (train - center) / scale
        query = (design[held_out] - center) / scale
        intercept = train_targets.mean(axis=0)
        centered_targets = train_targets - intercept
        if train.shape[1] <= len(train):
            system = train.T @ train + penalty * np.eye(train.shape[1])
            coefficients = cho_solve(cho_factor(system), train.T @ centered_targets)
        else:
            system = train @ train.T + penalty * np.eye(len(train))
            coefficients = train.T @ cho_solve(cho_factor(system), centered_targets)
        predictions[held_out] = intercept + query @ coefficients
    if not np.isfinite(predictions).all():
        raise FloatingPointError("proxy cross-fit generated nonfinite predictions")
    return {
        "normalized_predictions": predictions,
        "normalized_residuals": targets - predictions,
        "fold_ids": fold_ids,
        "audit": {
            "estimator": "molecule_grouped_ridge_proxy",
            "rows": len(targets),
            "fits": int(folds),
            "fold_seed": int(seed),
            "fold_row_counts": np.bincount(fold_ids).tolist(),
            "fold_molecule_counts": [int(len(np.unique(groups[fold_ids == fold]))) for fold in range(folds)],
            "penalty": float(penalty),
        },
    }


def noise_models(residuals, *, molecule_groups=None):
    """Construct R0–R3 from revealed-L residuals in fixed normalized coordinates.

    R3 shrinks the off-diagonal toward zero by the estimated sampling
    variance divided by its squared magnitude (clipped to one). With supplied
    molecules, off-diagonal sampling variation is estimated from molecule
    clusters. These effective residual scales include model error.
    """
    values = _endpoints(residuals, "residuals")
    n = len(values)
    if n < 2:
        raise ValueError("noise estimators require at least two residual rows")
    mean = values.mean(axis=0)
    centered = values - mean
    covariance = (centered.T @ centered) / (n - 1)
    diagonal = np.diag(covariance).copy()
    products = centered[:, 0] * centered[:, 1] * (n / (n - 1))
    if molecule_groups is None:
        sampling_variance = np.var(products, ddof=1) / n
        variance_units = n
    else:
        groups = _groups(molecule_groups, n)
        names, inverse = np.unique(groups, return_inverse=True)
        variance_units = len(names)
        if variance_units < 2:
            raise ValueError("cluster variance requires at least two distinct molecules")
        sums = np.bincount(inverse, weights=products - products.mean())
        sampling_variance = (sums @ sums) * variance_units / ((variance_units - 1) * n**2)
    cross_covariance = covariance[0, 1]
    alpha = min(1.0, float(sampling_variance / cross_covariance**2)) if cross_covariance else 1.0
    matrices = {
        "R0": np.eye(2),
        "R1": np.eye(2) * max(float(diagonal.mean()), VARIANCE_FLOOR),
        "R2": np.diag(np.maximum(diagonal, VARIANCE_FLOOR)),
        "R3": (1 - alpha) * covariance + alpha * np.diag(diagonal) + VARIANCE_FLOOR * np.eye(2),
    }
    eigenvalues = {name: np.linalg.eigvalsh(_noise(matrix)) for name, matrix in matrices.items()}
    audit = {
        "residual_rows": n,
        "mean_residual": mean.tolist(),
        "sample_covariance": covariance.tolist(),
        "shrinkage_alpha": alpha,
        "shrinkage_offdiagonal_sampling_variance": float(sampling_variance),
        "shrinkage_sampling_unit": "molecule" if molecule_groups is not None else "row",
        "shrinkage_sampling_units": variance_units,
        "variance_floor": VARIANCE_FLOOR,
        "eigenvalues": {name: spectrum.tolist() for name, spectrum in eigenvalues.items()},
        "condition_numbers": {name: float(spectrum[-1] / spectrum[0]) for name, spectrum in eigenvalues.items()},
    }
    return matrices, audit


def condition_on_residuals(calibration_factors, calibration_residuals, evaluation_factors, observation_noise):
    """Gaussian cross-row conditioning for disjoint calibration and evaluation rows."""
    calibration = _blocks(calibration_factors, "calibration_factors")
    evaluation = _blocks(evaluation_factors, "evaluation_factors", dimension=calibration.shape[-1])
    residuals = _endpoints(calibration_residuals, "calibration_residuals", rows=len(calibration))
    noise = _noise(observation_noise)
    root, design, noise_root = _precision_factor(calibration, np.eye(calibration.shape[-1]), noise)
    observations = solve_triangular(noise_root, residuals.T, lower=True).T.reshape(-1)
    shift = evaluation @ cho_solve((root, True), design.T @ observations)
    projected = _project(evaluation, root)
    return shift, noise + projected @ projected.swapaxes(-1, -2)


def probability_metrics(residuals, predictive_covariance, *, nominal=0.8):
    """Score a previously frozen Gaussian predictor on independently held-out rows."""
    errors = _endpoints(residuals, "residuals")
    covariance = np.asarray(predictive_covariance, dtype=np.float64)
    if (
        covariance.shape != (len(errors), 2, 2) or not np.isfinite(covariance).all()
        or not np.allclose(covariance, covariance.swapaxes(-1, -2), rtol=1e-12, atol=0)
        or not 0 < nominal < 1
    ):
        raise ValueError("expected aligned symmetric covariance blocks and nominal coverage in (0, 1)")
    root = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(root, errors[..., None]).squeeze(-1)
    variance = covariance.diagonal(axis1=1, axis2=2)
    half_width = norm.ppf((1.0 + nominal) / 2.0) * np.sqrt(variance)
    joint_nll = np.log(2 * np.pi) + np.log(root.diagonal(axis1=1, axis2=2)).sum(axis=1)
    joint_nll += np.square(whitened).sum(axis=1) / 2
    eigenvalues = np.linalg.eigvalsh(covariance)
    squared_errors = np.square(errors)
    rank_correlations = [
        float(spearmanr(squared_errors[:, i], variance[:, i]).statistic)
        if np.ptp(squared_errors[:, i]) and np.ptp(variance[:, i]) else None
        for i in range(2)
    ]
    return {
        "rows": len(errors),
        "nominal_coverage": float(nominal),
        "endpoint_coverage": (np.abs(errors) <= half_width).mean(axis=0).tolist(),
        "endpoint_mean_interval_width": (2 * half_width.mean(axis=0)).tolist(),
        "endpoint_mean_nll": (0.5 * (np.log(2 * np.pi * variance) + squared_errors / variance)).mean(axis=0).tolist(),
        "endpoint_spearman_squared_residual_variance": rank_correlations,
        "joint_mean_nll": float(joint_nll.mean()),
        "residual_correlation": (
            float(np.corrcoef(errors.T)[0, 1]) if np.ptp(errors[:, 0]) and np.ptp(errors[:, 1]) else None
        ),
        "mean_predictive_correlation": float(np.mean(covariance[:, 0, 1] / np.sqrt(variance.prod(axis=1)))),
        "min_predictive_eigenvalue": float(eigenvalues[:, 0].min()),
        "max_predictive_condition_number": float(np.max(eigenvalues[:, 1] / eigenvalues[:, 0])),
    }
