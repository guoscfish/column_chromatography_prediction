"""Compute expected teacher-relative risk reduction without reading U labels."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from studies.active_learning.numerical_al_v2_20261127.posterior import gradient_posterior_factors


def covariance_from_feedback(residuals, diagonal_shrinkage, minimum_eigenvalue):
    residuals = np.asarray(residuals, dtype=float)
    if residuals.ndim != 2 or residuals.shape[1] != 2 or len(residuals) < 2 or not np.isfinite(residuals).all():
        raise ValueError("Feedback needs finite paired V1/V2 residuals")
    full = np.cov(residuals, rowvar=False)
    shrunk = (1 - diagonal_shrinkage) * full + diagonal_shrinkage * np.diag(np.diag(full))
    eig, axes = np.linalg.eigh(shrunk)
    return (axes * np.maximum(eig, minimum_eigenvalue)) @ axes.T


def score_batch(pool_factor, selected, reference, teacher_gap, covariance, mean_mix, scale):
    """Score a signed mean correction and penalize its expected squared magnitude.

    The scenario mean is mean_mix times the teacher-predictor gap at selected rows.
    The scenario's centered V1/V2 covariance is common across rows and paired
    across endpoints. No distributional form is needed for squared risk.
    """
    width = pool_factor.shape[-1]
    design = pool_factor[selected].reshape(-1, width)
    innovation = np.eye(len(design)) + design @ design.T
    cross = pool_factor[reference].reshape(-1, width) @ design.T
    operator = cho_solve(cho_factor(innovation, lower=True), cross.T).T
    operator = operator.reshape(len(reference), 2, len(selected), 2)
    operator *= scale[None, :, None, None]
    mu = np.einsum("qebk,bk->qe", operator, mean_mix * teacher_gap[selected], optimize=True)
    variance = np.einsum("qebk,kl,qebl->qe", operator, covariance, operator, optimize=True)
    alignment = 2 * teacher_gap[reference] * mu
    penalty = mu**2 + variance
    return {"gain": float(np.mean(alignment - penalty)),
            "alignment": float(alignment.mean()), "mean_square": float(np.mean(mu**2)),
            "variance": float(variance.mean()),
            "by_endpoint_gain": (alignment - penalty).mean(axis=0).tolist()}


def rank_menu(bank, n_labeled, batches, predictor, teacher, covariance, *, mean_mix, endpoint_scale):
    """Use the same disjoint public-X reference for every batch and both scales."""
    predictor = np.asarray(predictor, dtype=float)
    teacher = np.asarray(teacher, dtype=float)
    n_pool = len(bank) - n_labeled
    if {predictor.shape, teacher.shape} != {(n_pool, 2)} or not (
        np.isfinite(predictor).all() and np.isfinite(teacher).all()
    ):
        raise ValueError("Teacher and predictor need finite U×2 values in frozen endpoint units")
    covariance = np.asarray(covariance, dtype=float)
    if covariance.shape != (2, 2) or not np.allclose(covariance, covariance.T):
        raise ValueError("Scenario covariance must be symmetric and 2×2")
    np.linalg.cholesky(covariance)
    all_positions = []
    for label, positions in batches.items():
        positions = np.asarray(positions)
        if (positions.ndim != 1 or not len(positions) or not np.issubdtype(positions.dtype, np.integer)
                or len(np.unique(positions)) != len(positions) or np.any(positions < 0) or np.any(positions >= n_pool)):
            raise ValueError(f"Invalid candidate positions for {label}")
        all_positions.extend(positions)
    reference = np.setdiff1d(np.arange(n_pool), all_positions)
    if not len(reference):
        raise ValueError("A common reference outside the candidate menu is required")
    factors = gradient_posterior_factors(bank[n_labeled:], bank[:n_labeled], prior_precision=1.0, observation_noise=np.eye(2))
    gap = teacher - predictor
    scores = {}
    rankings = {}
    for label, scale in (("shrunken", np.asarray(endpoint_scale, dtype=float)), ("unscaled", np.ones(2))):
        scores[label] = {name: score_batch(factors, np.asarray(positions), reference, gap, covariance, mean_mix, scale)
                         for name, positions in batches.items()}
        rankings[label] = sorted(scores[label], key=lambda name: scores[label][name]["gain"], reverse=True)
    return {"scores": scores, "rankings": rankings, "reference_size": len(reference),
            "reference_pool_positions": reference.tolist(),
            "q50_teacher_disagreement_rms": np.sqrt(np.mean(gap[reference] ** 2, axis=0)).tolist()}
