"""V2 fixed chemical geometry with ordered, label-free V3 acquisition."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2.protocol import stable_hash

from ..numerical_al_v2_20261127.numerical_selectors import (
    fixed_chemical_distances,
    joint_coverage_select,
)

CHEMICAL_COLUMNS = (
    "canonical_smiles", "PE/EA", "V/ul", "Volume of loading solvent/ul", "loading solvent",
)


def read_chemical_metadata(path):
    """Read only canonical IDs and the five recorded chemical covariates."""
    return pd.read_csv(path, usecols=["sample_id", *CHEMICAL_COLUMNS], dtype={"sample_id": str})


def fixed_chemical_matrix(frame, labeled, pool, *, scale_count=None):
    """Build the V2 matrix on L then U. A diagnostic may use an earlier L prefix for scale."""
    labeled, pool = np.asarray(labeled), np.asarray(pool)
    if any(indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
           for indices in (labeled, pool)):
        raise ValueError("L and U must be nonempty vectors of canonical row indices")
    ordered = np.r_[labeled, pool]
    if ordered.min() < 0 or ordered.max() >= len(frame) or len(np.unique(ordered)) != len(ordered):
        raise ValueError("L and U must be disjoint, unique and in the canonical frame")
    if "sample_id" in frame:
        identities = frame.iloc[ordered]["sample_id"]
        if identities.isna().any() or identities.duplicated().any():
            raise ValueError("canonical sample identity missing or repeated across L/U")
    if scale_count is None:
        scale_count = len(labeled)
    if type(scale_count) is not int or not 0 < scale_count <= len(labeled):
        raise ValueError("distance scales must be fitted on a nonempty prefix of L")
    metadata = frame.iloc[ordered].loc[:, CHEMICAL_COLUMNS]
    distance = fixed_chemical_distances(metadata, scale_count)
    tolerance = 128 * np.finfo(distance.dtype).eps * max(1.0, float(distance.max()))
    diagonal = float(np.abs(distance.diagonal()).max())
    if (not np.isfinite(distance).all() or distance.min() < 0 or diagonal > tolerance
            or not np.allclose(distance, distance.T, atol=tolerance, rtol=0.0)):
        raise ValueError("chemical dissimilarities must be finite, nonnegative, symmetric and zero on the diagonal")
    return distance


def select_fixed_chemical(frame, labeled, pool, batch_size=32):
    """Choose unique B32 pool positions by farthest-first using current L scales."""
    distance = fixed_chemical_matrix(frame, labeled, pool)
    return joint_coverage_select(distance, len(labeled), batch_size)


def acquire_fixed_chemical(context, labeled, pool, batch_size=32):
    """Return production positions and a label-free selector audit for the round receipt."""
    distance = fixed_chemical_matrix(context.data, labeled, pool)
    n = len(labeled)
    positions = joint_coverage_select(distance, n, batch_size)
    before = distance[n:, :n].min(axis=1)
    after = np.minimum(before, distance[n:, n + positions].min(axis=1))
    return positions, {
        "method": "fixed_chemical_coverage32",
        "geometry": "V2 equal unit-mean Tanimoto, descriptors and condition dissimilarities",
        "continuous_scale_fit_scope": "current_ordered_L",
        "scale_fit_ordered_ids_hash": stable_hash(context.ids(labeled)),
        "available_pool_rows": len(pool),
        "matrix_diagonal_max_abs": float(np.abs(distance.diagonal()).max()),
        "mean_radius_before": float(before.mean()),
        "mean_radius_after": float(after.mean()),
        "max_radius_before": float(before.max()),
        "max_radius_after": float(after.max()),
        "test_truth_access_count": 0,
    }
