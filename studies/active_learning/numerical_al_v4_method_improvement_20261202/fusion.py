"""Label-free chemical–latent distance fusion with V3 endpoint controls."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from src.qgeognn_al.active_learning_v2.coverage import coreset_tp_select
from src.qgeognn_al.active_learning_v2.lcmd import _squared_distances
from src.qgeognn_al.active_learning_v2.protocol import stable_hash

from ..numerical_al_v2_20261127.numerical_selectors import joint_coverage_select
from ..numerical_al_v3_long_horizon_20261129.fixed_chemical import fixed_chemical_matrix
from .facility import (
    CoverageSelection,
    _batch_size,
    _coverage_profile,
    _latent_distances,
    _reference_rows,
    _state_arrays,
    _uniform_facility,
)


@dataclass(frozen=True)
class FusionGeometry:
    latent: np.ndarray
    labeled: np.ndarray
    pool: np.ndarray
    latent_distances: np.ndarray
    chemical_distances: np.ndarray
    latent_scale: float
    chemical_scale: float
    latent_wall_seconds: float
    chemical_wall_seconds: float


def _mean_scale(distance):
    mean = float(distance.mean())
    if not np.isfinite(mean) or mean < 0:
        raise ValueError("distance scale must be finite and nonnegative")
    return mean if mean > 0 else 1.0


def build_fusion_geometry(frame, latent, labeled, pool):
    """Compute each distance once per checkpoint, for reuse across the alpha grid.

    The outer-train L/U pair means include the diagonal and give each component
    unit mean in mixtures. A zero component retains zero distance with scale 1.
    The V3 chemical kernel uses current L to scale its continuous covariates.
    """
    start = perf_counter()
    latent, labeled, pool = _state_arrays(latent, labeled, pool)
    latent_distance = _squared_distances(latent, latent)
    _, groups = np.unique(latent, axis=0, return_inverse=True)
    latent_distance[groups[:, None] == groups] = 0.0
    latent_scale = _mean_scale(latent_distance)
    latent_wall_seconds = perf_counter() - start
    start = perf_counter()
    chemical_distance = fixed_chemical_matrix(frame, labeled, pool)
    chemical_scale = _mean_scale(chemical_distance)
    return FusionGeometry(latent, labeled, pool, latent_distance, chemical_distance,
                          latent_scale, chemical_scale, latent_wall_seconds, perf_counter() - start)


def _validate_alpha(alpha):
    if not np.isscalar(alpha) or not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be a finite scalar from zero through one")


def fusion_distances(geometry, alpha):
    """Return the normalized convex mixture on ordered outer-train [L,U]."""
    _validate_alpha(alpha)
    distance = np.multiply(geometry.chemical_distances, (1.0 - alpha) / geometry.chemical_scale)
    for start in range(0, len(distance), 256):
        rows = slice(start, start + 256)
        distance[rows] += (alpha / geometry.latent_scale) * geometry.latent_distances[rows]
    return distance


def select_from_fusion_geometry(geometry, batch_size, *, alpha=0.75, selector="coreset", reference_indices=None):
    """Select with a cached geometry. Fixed reference changes FL's objective only.

    The pure endpoints use the native representation units so near-tied V3
    selections do not incur a new floating-point normalization operation.
    """
    _validate_alpha(alpha)
    if selector not in {"coreset", "facility"}:
        raise ValueError("selector must be coreset or facility")
    labeled, pool = geometry.labeled, geometry.pool
    n_labeled = len(labeled)
    _batch_size(batch_size, len(pool))
    reference, reference_rows = _reference_rows(labeled, pool, reference_indices)

    distance_started = perf_counter()
    if alpha == 0:
        distance = geometry.chemical_distances
    elif alpha == 1:
        distance = geometry.latent_distances
    else:
        distance = fusion_distances(geometry, alpha)
    distance_wall_seconds = perf_counter() - distance_started

    if selector == "facility":
        def distances(rows):
            if alpha == 1:
                return _latent_distances(geometry.latent, n_labeled, rows)
            return distance[rows, :n_labeled], distance[rows, n_labeled:]

        result = _uniform_facility(distances, n_labeled, reference_rows, batch_size)
        distance_wall_seconds += result.audit["distance_wall_seconds"]
    else:
        labeled_distance = distance[reference_rows, :n_labeled]
        candidate_distance = distance[reference_rows, n_labeled:]
        distance_wall_seconds = perf_counter() - distance_started
        start = perf_counter()
        if batch_size == 0:
            positions = np.empty(0, dtype=np.int64)
        elif alpha == 1:
            positions = coreset_tp_select(geometry.latent[n_labeled:], geometry.latent[:n_labeled], batch_size)
        else:
            positions = joint_coverage_select(distance, n_labeled, batch_size)
        nearest_before = labeled_distance.min(axis=1)
        nearest = nearest_before.copy()
        initial_scores = distance[n_labeled:, :n_labeled].min(axis=1)
        coverage_scores = initial_scores.copy()
        trace = []
        for step, position in enumerate(positions):
            trace.append({"selection_order": step, "pool_position": int(position),
                          "nearest_candidate_distance": float(coverage_scores[position])})
            np.minimum(coverage_scores, distance[n_labeled:, n_labeled + position], out=coverage_scores)
            np.minimum(nearest, candidate_distance[:, position], out=nearest)
        result = CoverageSelection(
            positions, initial_scores, nearest_before, nearest, tuple(trace),
            {"objective": "farthest_first_current_u", "reference_rows": len(reference),
             "candidate_rows": len(pool), "distance_matrix_bytes": distance.nbytes,
             "greedy_wall_seconds": perf_counter() - start,
             "coverage_before": _coverage_profile(nearest_before), "coverage_after": _coverage_profile(nearest),
             "test_truth_access_count": 0},
        )

    return replace(result, audit={
        **result.audit,
        "representation": "chemical_latent",
        "alpha_latent": float(alpha),
        "latent_scale": geometry.latent_scale,
        "chemical_scale": geometry.chemical_scale,
        "mixture_scale_scope": "current_ordered_outer_train_l_u_pair_mean",
        "chemical_continuous_scale_fit_scope": "current_ordered_l",
        "distance_units": "native_endpoint" if alpha in {0, 1} else "normalized_mixture",
        "reference_mode": "current_u" if reference_indices is None else "fixed",
        "reference_indices_ordered_hash": stable_hash(reference.tolist()),
        "reference_role": "objective" if selector == "facility" else "coverage_assessment",
        "cached_geometry_bytes": geometry.latent_distances.nbytes + geometry.chemical_distances.nbytes,
        "latent_distance_wall_seconds": geometry.latent_wall_seconds,
        "chemical_distance_wall_seconds": geometry.chemical_wall_seconds,
        "distance_wall_seconds": distance_wall_seconds,
    })


def select_fusion(frame, latent, labeled, pool, batch_size, *, alpha=0.75, selector="coreset", reference_indices=None):
    geometry = build_fusion_geometry(frame, latent, labeled, pool)
    return select_from_fusion_geometry(geometry, batch_size, alpha=alpha, selector=selector,
                                       reference_indices=reference_indices)
