"""Two-output Gaussian experimental design for row-level QGeoGNN acquisitions."""
from __future__ import annotations

import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from src.qgeognn_al.active_learning_v2.block_ivr import block_batch_ivr, normalize_blocks


def _blocks(values, name, *, dimension=None, allow_empty=False):
    array = np.asarray(values, dtype=np.float64)
    if (
        array.ndim != 3 or array.shape[1] != 2 or array.shape[2] == 0
        or (not allow_empty and not len(array))
        or (dimension is not None and array.shape[2] != dimension)
        or not np.isfinite(array).all()
    ):
        raise ValueError(f"{name} must be finite and shaped rows x 2 x features")
    return array


def _noise(values, name="observation_noise"):
    matrix = np.asarray(values, dtype=np.float64)
    if (
        matrix.shape != (2, 2) or not np.isfinite(matrix).all()
        or not np.allclose(matrix, matrix.T, rtol=1e-12, atol=0)
    ):
        raise ValueError(f"{name} must be a symmetric finite 2 x 2 matrix")
    matrix = (matrix + matrix.T) / 2
    np.linalg.cholesky(matrix)
    return matrix


def _risk_matrix(weights):
    matrix = np.asarray(weights, dtype=np.float64)
    if matrix.shape == (2,):
        matrix = np.diag(matrix)
    if (
        matrix.shape != (2, 2) or not np.isfinite(matrix).all()
        or not np.allclose(matrix, matrix.T, rtol=1e-12, atol=0)
    ):
        raise ValueError("risk_weights must be a finite length-2 vector or symmetric 2 x 2 matrix")
    matrix = (matrix + matrix.T) / 2
    spectrum = np.linalg.eigvalsh(matrix)
    if spectrum[-1] <= 0 or spectrum[0] < -1e-12 * spectrum[-1]:
        raise ValueError("risk_weights must be nonzero positive semidefinite")
    return matrix


def _reference_probabilities(length, weights):
    if weights is None:
        return np.full(length, 1 / length)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        weights.shape != (length,) or not np.isfinite(weights).all()
        or np.any(weights < 0) or weights.max() <= 0
    ):
        raise ValueError("reference_weights must be finite nonnegative masses with a positive sum")
    scaled = weights / weights.max()
    return scaled / scaled.sum()


def _precision(values, dimension):
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim == 0:
        matrix = float(matrix) * np.eye(dimension)
    if (
        matrix.shape != (dimension, dimension) or not np.isfinite(matrix).all()
        or not np.allclose(matrix, matrix.T, rtol=1e-12, atol=0)
    ):
        raise ValueError("prior_precision must be a finite symmetric matrix or positive scalar")
    matrix = (matrix + matrix.T) / 2
    np.linalg.cholesky(matrix)
    return matrix


def _left_whiten(blocks, root):
    """Apply a common triangular output transform to every observation block."""
    reshaped = blocks.transpose(1, 0, 2).reshape(2, -1)
    return solve_triangular(root, reshaped, lower=True).reshape(
        2, len(blocks), blocks.shape[-1]
    ).transpose(1, 0, 2)


def _project(blocks, root):
    """Transform J into J L^-T for precision L L^T."""
    return solve_triangular(
        root, blocks.reshape(-1, blocks.shape[-1]).T, lower=True
    ).T.reshape(blocks.shape)


def _precision_factor(labeled, prior_precision, observation_noise):
    noise_root = np.linalg.cholesky(observation_noise)
    design = _left_whiten(labeled, noise_root).reshape(-1, labeled.shape[-1])
    return np.linalg.cholesky(prior_precision + design.T @ design), design, noise_root


def gradient_posterior_factors(jacobian, labeled_jacobian, *, prior_precision, observation_noise):
    """Linearized latent GP factors using only the labeled design and fixed noise."""
    jacobian = _blocks(jacobian, "jacobian")
    dimension = jacobian.shape[-1]
    labeled = _blocks(labeled_jacobian, "labeled_jacobian", dimension=dimension, allow_empty=True)
    noise = _noise(observation_noise)
    root, _, _ = _precision_factor(labeled, _precision(prior_precision, dimension), noise)
    return _project(jacobian, root)


def fixed_rms_gradient_blocks(blocks, reference_blocks):
    """Use the historical unit-noise RMS convention as an explicit preprocessing step."""
    reference, raw_mean_squared_norm = normalize_blocks(_blocks(reference_blocks, "reference_blocks"))
    blocks = _blocks(blocks, "blocks", dimension=reference.shape[-1], allow_empty=True)
    return blocks / np.sqrt(raw_mean_squared_norm), raw_mean_squared_norm


def unit_noise_block_ivr(jacobian, labeled_positions, candidate_positions, batch_size=32, *, backward=False):
    """Historical unit-noise baseline, including its frozen normalization and BAIT diagnostic."""
    return block_batch_ivr(
        jacobian, labeled_positions, candidate_positions, batch_size, backward=backward
    )


def _validate_batch_size(batch_size, available):
    if (
        isinstance(batch_size, (bool, np.bool_))
        or not isinstance(batch_size, (int, np.integer))
        or not 1 <= batch_size <= available
    ):
        raise ValueError("batch_size must be an integer in [1, number of candidates]")


def _reference_moment(reference, target_loss, probabilities):
    weighted = (target_loss @ reference) * probabilities[:, None, None]
    components = reference.reshape(-1, reference.shape[-1])
    moment = components.T @ weighted.reshape(components.shape)
    return (moment + moment.T) / 2


def _conditional_scores(candidate, q, h, noise):
    innovation = noise + q @ candidate.swapaxes(-1, -2)
    root = np.linalg.cholesky((innovation + innovation.swapaxes(-1, -2)) / 2)
    numerator = q @ h.swapaxes(-1, -2)
    whitened = np.linalg.solve(root, np.linalg.solve(root, numerator).swapaxes(-1, -2))
    scores = np.trace(whitened, axis1=-2, axis2=-1)
    tolerance = 64 * np.finfo(np.float64).eps * max(np.max(np.abs(scores)), 1e-16)
    if not np.isfinite(scores).all() or scores.min() < -tolerance:
        raise FloatingPointError("invalid conditional risk reduction")
    return np.maximum(scores, 0)


def _update(selected_position, candidate, covariance, q, h, noise):
    selected = candidate[selected_position]
    q_selected = q[selected_position].copy()
    h_selected = h[selected_position].copy()
    innovation = noise + q_selected @ selected.T
    factor = cho_factor((innovation + innovation.T) / 2, lower=True, check_finite=False)
    cross = q @ selected.T
    q -= cross @ cho_solve(factor, q_selected, check_finite=False)
    h -= cross @ cho_solve(factor, h_selected, check_finite=False)
    covariance -= q_selected.T @ cho_solve(factor, q_selected, check_finite=False)
    covariance[...] = (covariance + covariance.T) / 2


def _batch_risk(candidate, moment, batch_size, selected_positions=None):
    noise = np.eye(2)
    dimension = candidate.shape[-1]
    covariance = np.eye(dimension)
    q = candidate.copy()
    h = q @ moment
    initial_risk = float(np.trace(moment))
    initial_scores = _conditional_scores(candidate, q, h, noise)
    selected, trace = [], []
    available = np.ones(len(candidate), dtype=bool)
    previous_risk = initial_risk
    for step in range(batch_size):
        scores = initial_scores.copy() if step == 0 else _conditional_scores(candidate, q, h, noise)
        scores[~available] = -np.inf
        winner = int(np.argmax(scores)) if selected_positions is None else int(selected_positions[step])
        _update(winner, candidate, covariance, q, h, noise)
        risk = float(np.einsum("ij,ji->", covariance, moment))
        if (
            not np.isfinite(risk)
            or not np.isclose(previous_risk - risk, scores[winner], rtol=1e-7,
                              atol=1e-11 * max(initial_risk, 1e-16))
        ):
            raise FloatingPointError("conditional score disagrees with covariance update")
        trace.append({
            "candidate_position": winner, "score": float(scores[winner]),
            "risk_before": previous_risk, "risk_after": risk,
        })
        previous_risk = risk
        available[winner] = False
        selected.append(winner)

    # A single direct solve guards the cumulative Woodbury updates. The
    # candidate blocks have already been whitened in the observation space.
    chosen = candidate[selected].reshape(-1, dimension)
    direct = cho_solve(cho_factor(np.eye(dimension) + chosen.T @ chosen, lower=True), np.eye(dimension))
    if not np.allclose(covariance, direct, rtol=1e-7, atol=1e-9):
        raise FloatingPointError("conditional covariance disagrees with direct posterior")
    return selected, initial_scores, trace, initial_risk, covariance, float(np.max(np.abs(covariance - direct)))


def posterior_ivr(
    candidate_factors, reference_factors, batch_size=32, *,
    observation_noise, risk_weights, reference_weights=None, selected_candidate_positions=None,
):
    """Greedy IVR or evaluation of a sealed batch under the same latent posterior.

    Candidate positions are local to candidate_factors. Reference rows may be
    different rows and stay fixed throughout the batch. Observation noise is
    independent across experiments and has a common positive definite 2 x 2 matrix.
    """
    started = time.perf_counter()
    candidate = _blocks(candidate_factors, "candidate_factors")
    reference = _blocks(reference_factors, "reference_factors", dimension=candidate.shape[-1])
    _validate_batch_size(batch_size, len(candidate))
    if selected_candidate_positions is not None:
        positions = np.asarray(selected_candidate_positions)
        if (
            positions.shape != (batch_size,) or positions.dtype.kind not in "iu"
            or len(np.unique(positions)) != batch_size or np.any(positions < 0)
            or np.any(positions >= len(candidate))
        ):
            raise ValueError("sealed batch positions must be unique and in range")
    else:
        positions = None
    noise = _noise(observation_noise)
    target_loss = _risk_matrix(risk_weights)
    probabilities = _reference_probabilities(len(reference), reference_weights)
    moment = _reference_moment(reference, target_loss, probabilities)
    selected, scores, trace, initial, covariance, direct_error = _batch_risk(
        _left_whiten(candidate, np.linalg.cholesky(noise)), moment, batch_size, positions
    )
    endpoint_final_risk = np.einsum(
        "ned,ned,n->e", reference @ covariance, reference, probabilities
    )
    return {
        "selected_candidate_positions": selected,
        "initial_scores": scores,
        "trace": trace,
        "audit": {
            "candidate_rows": len(candidate),
            "reference_rows": len(reference),
            "factor_dimension": candidate.shape[-1],
            "initial_risk": initial,
            "final_risk": trace[-1]["risk_after"],
            "endpoint_final_risk_unweighted": endpoint_final_risk.tolist(),
            "parameter_covariance_min_eigenvalue": float(np.linalg.eigvalsh(covariance)[0]),
            "direct_covariance_max_error": direct_error,
            "noise_covariance": noise.tolist(),
            "target_loss": target_loss.tolist(),
            "elapsed_seconds": time.perf_counter() - started,
        },
    }


def gradient_ivr(
    candidate_jacobian, labeled_jacobian, reference_jacobian, batch_size=32, *,
    prior_precision, observation_noise, risk_weights, reference_weights=None,
    selected_candidate_positions=None,
):
    """Linearize both q50 endpoints in the same parameter space and condition on L."""
    candidate = _blocks(candidate_jacobian, "candidate_jacobian")
    dimension = candidate.shape[-1]
    labeled = _blocks(labeled_jacobian, "labeled_jacobian", dimension=dimension, allow_empty=True)
    reference = _blocks(reference_jacobian, "reference_jacobian", dimension=dimension)
    noise = _noise(observation_noise)
    root, _, _ = _precision_factor(labeled, _precision(prior_precision, dimension), noise)
    result = posterior_ivr(
        _project(candidate, root), _project(reference, root), batch_size,
        observation_noise=noise, risk_weights=risk_weights, reference_weights=reference_weights,
        selected_candidate_positions=selected_candidate_positions,
    )
    result["audit"]["labeled_rows"] = len(labeled)
    return result


def ensemble_factors(member_q50):
    """Centered stacked q50 predictions, scaled for unbiased empirical covariance.

    The input convention is member x row x 2 in fixed normalized output units.
    Centering is across members independently at each row and output.
    """
    values = np.asarray(member_q50, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] < 2 or not values.shape[1] or values.shape[2] != 2:
        raise ValueError("member_q50 must be shaped K x rows x 2 with K >= 2")
    if not np.isfinite(values).all():
        raise ValueError("ensemble predictions must be finite")
    return np.moveaxis(values - values.mean(axis=0), 0, -1) / np.sqrt(len(values) - 1)


def qbc_scores(factors, *, risk_weights=(0.5, 0.5)):
    """Weighted epistemic standard-deviation norm on the supplied latent posterior."""
    factors = _blocks(factors, "factors")
    target_loss = _risk_matrix(risk_weights)
    variance = np.einsum("ned,ned->n", factors, target_loss @ factors)
    return np.sqrt(np.maximum(variance, 0))


def factor_diagnostics(factors):
    """Report implicit covariance spectrum with zero eigenvalues omitted from storage."""
    factors = _blocks(factors, "factors")
    flattened = factors.reshape(-1, factors.shape[-1])
    singular = np.linalg.svd(flattened, compute_uv=False)
    tolerance = max(flattened.shape) * np.finfo(factors.dtype).eps * singular[0]
    spectrum = np.square(singular[singular > tolerance])
    total = float(spectrum.sum())
    probabilities = spectrum / total if total else spectrum
    marginal = factors @ factors.swapaxes(-1, -2)
    marginal_scale = np.sqrt(marginal[:, 0, 0] * marginal[:, 1, 1])
    valid = marginal_scale > 0
    joint_dimension = len(flattened)
    return {
        "joint_dimension": joint_dimension,
        "numerical_rank": len(spectrum),
        "effective_rank": float(np.exp(-probabilities @ np.log(probabilities))) if total else 0.0,
        "positive_eigenvalues": spectrum.tolist(),
        "positive_subspace_condition_number": float(spectrum[0] / spectrum[-1]) if total else None,
        "full_covariance_singular": len(spectrum) < joint_dimension,
        "mean_epistemic_variance": np.diagonal(marginal, axis1=1, axis2=2).mean(axis=0).tolist(),
        "mean_cross_output_epistemic_covariance": float(marginal[:, 0, 1].mean()),
        "cross_output_correlation_defined_rows": int(valid.sum()),
        "mean_cross_output_epistemic_correlation": (
            float(np.mean(marginal[valid, 0, 1] / marginal_scale[valid])) if np.any(valid) else None
        ),
    }


def gaussian_epig_scores(
    candidate_factors, reference_factors, *, observation_noise, reference_noise=None,
    reference_weights=None, candidate_chunk=64, reference_chunk=128,
):
    """Singleton expected predictive information with shared Gaussian latent factors.

    Candidate and reference measurement noises are independent, including when
    their row IDs coincide. Supply a disjoint reference population to remove
    hypothetical repeated measurement at a candidate from this estimand.
    """
    candidate = _blocks(candidate_factors, "candidate_factors")
    reference = _blocks(reference_factors, "reference_factors", dimension=candidate.shape[-1])
    if any(
        isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size < 1
        for size in (candidate_chunk, reference_chunk)
    ):
        raise ValueError("EPIG chunk sizes must be positive integers")
    noise = _noise(observation_noise)
    ref_noise = noise if reference_noise is None else _noise(reference_noise, "reference_noise")
    probabilities = _reference_probabilities(len(reference), reference_weights)
    candidate = np.linalg.solve(np.linalg.cholesky(noise + candidate @ candidate.swapaxes(-1, -2)), candidate)
    reference = np.linalg.solve(np.linalg.cholesky(ref_noise + reference @ reference.swapaxes(-1, -2)), reference)
    scores = np.zeros(len(candidate))
    for start in range(0, len(candidate), candidate_chunk):
        c_slice = slice(start, start + candidate_chunk)
        for offset in range(0, len(reference), reference_chunk):
            r_slice = slice(offset, offset + reference_chunk)
            cross = candidate[c_slice, None] @ reference[None, r_slice].swapaxes(-1, -2)
            singular = np.linalg.svd(cross, compute_uv=False)
            if np.any(singular >= 1):
                raise FloatingPointError("predictive joint covariance is numerically singular")
            information = -0.5 * np.log1p(-np.square(singular)).sum(axis=-1)
            scores[c_slice] += information @ probabilities[r_slice]
    return scores


def _latent_endpoint_design(features, dimension=None):
    features = np.asarray(features, dtype=np.float64)
    if (
        features.ndim != 2 or min(features.shape) == 0 or not np.isfinite(features).all()
        or (dimension is not None and features.shape[1] != dimension)
    ):
        raise ValueError("latent features must be finite rows x features")
    augmented = np.c_[np.ones(len(features)), features]
    size = augmented.shape[1]
    result = np.zeros((len(features), 2, 2 * size))
    result[:, 0, :size] = augmented
    result[:, 1, size:] = augmented
    return result


def latent_blr(
    labeled_latent, labeled_targets, prediction_latent, *, prior_precision, observation_noise,
):
    """Conjugate BLR with a frozen encoder, two intercepts and two latent heads.

    Labeled targets are the only labels consumed. Mean and factors have those
    same units. Observed outcome variance adds the separately configured noise.
    """
    labeled = _latent_endpoint_design(labeled_latent)
    dimension = labeled.shape[-1]
    prediction = _latent_endpoint_design(prediction_latent, dimension=dimension // 2 - 1)
    targets = np.asarray(labeled_targets, dtype=np.float64)
    if targets.shape != (len(labeled), 2) or not np.isfinite(targets).all():
        raise ValueError("labeled_targets must be finite rows x 2")
    noise = _noise(observation_noise)
    root, design, noise_root = _precision_factor(labeled, _precision(prior_precision, dimension), noise)
    whitened_targets = solve_triangular(noise_root, targets.T, lower=True).T.reshape(-1)
    center = cho_solve((root, True), design.T @ whitened_targets)
    factors = _project(prediction, root)
    return {
        "mean": prediction @ center,
        "latent_factors": factors,
        "predictive_marginal_covariance": noise + factors @ factors.swapaxes(-1, -2),
        "observation_noise": noise,
    }
