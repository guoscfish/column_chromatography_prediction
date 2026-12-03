"""Exact average-coverage acquisition on the current checkpoint's latent bank."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from src.qgeognn_al.active_learning_v2.lcmd import _squared_distances
from src.qgeognn_al.active_learning_v2.protocol import stable_hash


@dataclass(frozen=True)
class CoverageSelection:
    selected_pool_positions: np.ndarray
    initial_scores: np.ndarray
    nearest_before: np.ndarray
    nearest_after: np.ndarray
    trace: tuple[dict, ...]
    audit: dict


def _canonical_indices(values):
    indices = np.asarray(values)
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
        raise ValueError("canonical indices must be one-dimensional integer rows")
    return indices.astype(np.int64, copy=False)


def _state_arrays(latent, labeled, pool):
    labeled, pool = _canonical_indices(labeled), _canonical_indices(pool)
    ordered = np.concatenate((labeled, pool))
    latent = np.asarray(latent, dtype=np.float64)
    if not len(labeled) or np.any(ordered < 0) or len(np.unique(ordered)) != len(ordered):
        raise ValueError("current L and U must contain disjoint unique canonical rows and nonempty L")
    if (latent.ndim != 2 or len(latent) != len(ordered) or not latent.shape[1]
            or not np.isfinite(latent).all()):
        raise ValueError("latent bank must contain finite features in ordered [L,U] rows")
    return latent, labeled, pool


def _reference_rows(labeled, pool, reference_indices):
    if reference_indices is None:
        return pool, np.arange(len(labeled), len(labeled) + len(pool))
    reference = _canonical_indices(reference_indices)
    if not len(reference) or len(np.unique(reference)) != len(reference):
        raise ValueError("fixed reference must contain nonempty unique canonical rows")
    positions_by_index = {index: position for position, index in enumerate(np.r_[labeled, pool])}
    try:
        positions = np.asarray([positions_by_index[index] for index in reference], dtype=np.int64)
    except KeyError as error:
        raise ValueError("reference is outside the current ordered L/U bank") from error
    return reference, positions


def _batch_size(batch_size, n_candidates):
    if (not isinstance(batch_size, (int, np.integer)) or isinstance(batch_size, bool)
            or not 0 <= batch_size <= n_candidates):
        raise ValueError("batch size must be an integer from zero through candidate count")


def _coverage_profile(nearest):
    if not len(nearest):
        return dict.fromkeys(("mean", "max", "p50", "p90", "p95", "p99"), 0.0)
    quantiles = np.quantile(nearest, [0.5, 0.9, 0.95, 0.99])
    return {"mean": float(nearest.mean()), "max": float(nearest.max()),
            **dict(zip(("p50", "p90", "p95", "p99"), quantiles.tolist()))}


def select_facility(reference_to_labeled, reference_to_candidates, batch_size, *, weights=None, block_size=256):
    """Greedily minimize weighted squared-distance coverage over the supplied reference.

    Both input matrices use the same reference order on axis zero. Axis one is
    labeled order or legal candidate order respectively. Exact score ties use
    the first remaining candidate. Explicit nonnegative weights are normalized.
    """
    started = perf_counter()
    labeled_distances = np.asarray(reference_to_labeled, dtype=np.float64)
    candidate_distances = np.ascontiguousarray(np.asarray(reference_to_candidates, dtype=np.float64).T)
    if (labeled_distances.ndim != 2 or candidate_distances.ndim != 2
            or not labeled_distances.shape[1]
            or labeled_distances.shape[0] != candidate_distances.shape[1]
            or any(not np.isfinite(x).all() or np.any(x < 0)
                   for x in (labeled_distances, candidate_distances))):
        raise ValueError("expected finite nonnegative distances with matched reference rows and nonempty L")
    n_candidates, n_reference = candidate_distances.shape
    _batch_size(batch_size, n_candidates)
    if not n_reference and n_candidates:
        raise ValueError("a nonempty pool requires a nonempty reference")
    if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError("block size must be a positive integer")
    reference_weights = np.full(n_reference, 1.0 / n_reference) if n_reference else np.empty(0)
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        total = weights.sum()
        if (weights.shape != (n_reference,) or not np.isfinite(weights).all()
                or not np.isfinite(total) or np.any(weights < 0) or total <= 0):
            raise ValueError("reference weights must be finite, nonnegative and have positive mass")
        reference_weights = weights / total

    nearest_before = labeled_distances.min(axis=1)
    nearest = nearest_before.copy()
    available = np.ones(n_candidates, dtype=bool)
    scores = np.empty(n_candidates)
    gains = np.empty((min(block_size, n_candidates), n_reference))
    initial_scores = np.empty(n_candidates)
    selected, trace = [], []
    for step in range(max(1, batch_size)):
        for start in range(0, n_candidates, block_size):
            stop = min(start + block_size, n_candidates)
            block = gains[:stop - start]
            np.subtract(nearest, candidate_distances[start:stop], out=block)
            np.maximum(block, 0.0, out=block)
            scores[start:stop] = np.einsum("ij,j->i", block, reference_weights)
        if step == 0:
            initial_scores[:] = scores
        if batch_size == 0:
            break
        scores[~available] = -np.inf
        point = int(np.argmax(scores))
        prior_cost = float(nearest @ reference_weights)
        np.minimum(nearest, candidate_distances[point], out=nearest)
        trace.append({
            "selection_order": step,
            "pool_position": point,
            "marginal_gain": float(scores[point]),
            "coverage_cost_before": prior_cost,
            "coverage_cost_after": float(nearest @ reference_weights),
        })
        available[point] = False
        selected.append(point)

    return CoverageSelection(
        np.asarray(selected, dtype=np.int64), initial_scores, nearest_before, nearest, tuple(trace),
        {"objective": "minimum_reference_average_nearest_distance", "reference_rows": n_reference,
         "candidate_rows": n_candidates, "reference_weights_ordered_hash": stable_hash(reference_weights.tolist()),
         "distance_matrix_bytes": labeled_distances.nbytes + candidate_distances.nbytes,
         "gain_workspace_bytes": gains.nbytes, "greedy_wall_seconds": perf_counter() - started,
         "coverage_before": _coverage_profile(nearest_before), "coverage_after": _coverage_profile(nearest),
         "coverage_cost_before": float(nearest_before @ reference_weights),
         "coverage_cost_after": float(nearest @ reference_weights), "test_truth_access_count": 0},
    )


def _latent_distances(latent, n_labeled, reference_rows):
    reference = latent[reference_rows]
    labeled_distances = _squared_distances(reference, latent[:n_labeled])
    candidate_distances = _squared_distances(latent[n_labeled:], reference).T
    _, groups = np.unique(latent, axis=0, return_inverse=True)
    reference_groups = groups[reference_rows, None]
    labeled_distances[reference_groups == groups[None, :n_labeled]] = 0.0
    candidate_distances[reference_groups == groups[None, n_labeled:]] = 0.0
    return labeled_distances, candidate_distances


def _uniform_facility(distance_builder, n_labeled, reference_rows, batch_size):
    """Omit the identically zero terms contributed by existing centers."""
    work_order = np.flatnonzero(reference_rows >= n_labeled)
    work_order = work_order[np.argsort(reference_rows[work_order], kind="stable")]
    if not len(work_order):
        work_order = np.arange(len(reference_rows))
    start = perf_counter()
    labeled_distances, candidate_distances = distance_builder(reference_rows[work_order])
    if len(work_order) and np.all(reference_rows[work_order] < n_labeled):
        labeled_distances = np.zeros_like(labeled_distances)
    distance_wall_seconds = perf_counter() - start
    result = select_facility(labeled_distances, candidate_distances, batch_size)
    n_reference = len(reference_rows)
    scale = len(work_order) / n_reference if n_reference else 1.0
    nearest_before = np.zeros(n_reference)
    nearest_after = np.zeros(n_reference)
    nearest_before[work_order] = result.nearest_before
    nearest_after[work_order] = result.nearest_after
    trace = tuple({**row, **{key: row[key] * scale for key in (
        "marginal_gain", "coverage_cost_before", "coverage_cost_after")}} for row in result.trace)
    return replace(result, initial_scores=result.initial_scores * scale, nearest_before=nearest_before,
                   nearest_after=nearest_after, trace=trace, audit={
        **result.audit,
        "distance_wall_seconds": distance_wall_seconds,
        "reference_rows": n_reference,
        "computed_reference_rows": len(work_order),
        "reference_weights_ordered_hash": stable_hash([1.0 / n_reference] * n_reference if n_reference else []),
        "coverage_before": _coverage_profile(nearest_before),
        "coverage_after": _coverage_profile(nearest_after),
        "coverage_cost_before": result.audit["coverage_cost_before"] * scale,
        "coverage_cost_after": result.audit["coverage_cost_after"] * scale,
    })


def select_latent_facility(latent, labeled, pool, batch_size, reference_indices=None):
    """Run FL-U or fixed-reference FL using canonical IDs to map the latent bank."""
    latent, labeled, pool = _state_arrays(latent, labeled, pool)
    reference, reference_rows = _reference_rows(labeled, pool, reference_indices)
    result = _uniform_facility(lambda rows: _latent_distances(latent, len(labeled), rows),
                               len(labeled), reference_rows, batch_size)
    return replace(result, audit={
        **result.audit,
        "representation": "qgeognn_main_latent_squared_euclidean",
        "reference_mode": "current_u" if reference_indices is None else "fixed",
        "reference_indices_ordered_hash": stable_hash(reference.tolist()),
    })
