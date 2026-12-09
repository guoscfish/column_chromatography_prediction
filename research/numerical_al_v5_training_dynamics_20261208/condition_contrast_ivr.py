"""Current-U IVR with a fixed trace-balanced condition-difference target."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.resources import SOURCE_DATA
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import PHYSICAL_KEYS, strict_pairs
from studies.active_learning.numerical_al_v2_20261127.posterior import gradient_ivr
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import reference_positions

AXES = ("EA_fraction", "V/ul")
TARGET_WEIGHTS = (0.5, 0.25, 0.25)
PUBLIC_COLUMNS = tuple(column for column in PHYSICAL_KEYS if column != "EA_fraction") + ("PE/EA", "sample_id")


def load_public_conditions(source: Path = SOURCE_DATA) -> pd.DataFrame:
    """Load just the explicit public metadata fields, in canonical order."""
    frame = pd.read_csv(source, usecols=list(PUBLIC_COLUMNS), dtype={"sample_id": str})
    ratio = frame.pop("PE/EA").astype("string").str.split("/", n=1, expand=True)
    ratio = ratio.reindex(columns=[0, 1]).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    total = ratio.sum(axis=1)
    ea = np.divide(ratio[:, 1], total, out=np.full(len(frame), np.nan), where=total > 0)
    frame["EA_fraction"] = np.round(ea, 10)
    if frame.sample_id.isna().any() or frame.sample_id.duplicated().any():
        raise ValueError("Malformed public canonical identities")
    return frame


def _mean_diagonal(bank):
    return float(np.einsum("ned,ned->", bank, bank) / (2 * len(bank)))


def _build_target(candidate, pool, public_conditions, *, max_trace_scale=None):
    if max_trace_scale is not None and (not np.isfinite(max_trace_scale) or max_trace_scale <= 0):
        raise ValueError("Maximum contrast trace scale must be finite and positive")
    if not set(PHYSICAL_KEYS + ("sample_id",)).issubset(public_conditions.columns):
        raise ValueError("Missing public strict-match metadata")
    # Index only U, then reset so the reused pairing helper returns pool coordinates.
    frame = public_conditions.iloc[pool][list(PHYSICAL_KEYS + ("sample_id",))].reset_index(drop=True)
    if frame.sample_id.isna().any() or frame.sample_id.duplicated().any():
        raise ValueError("Malformed public candidate identities")
    paired = {axis: [] for axis in AXES}
    left_right = {axis: [] for axis in AXES}
    complete = frame.dropna(subset=list(PHYSICAL_KEYS))
    for axis, left, right in strict_pairs(complete):
        if axis in paired:
            contrast = candidate[right].mean(axis=0) - candidate[left].mean(axis=0)
            paired[axis].append(contrast)
            left_right[axis].append([pool[left].tolist(), pool[right].tolist()])
    global_trace = _mean_diagonal(candidate)
    if not np.isfinite(global_trace) or global_trace <= 0:
        raise ValueError("Current-U kernel has no usable signal")
    references = [candidate]
    details = {"current_u": {"reference_blocks": len(candidate), "raw_trace": global_trace,
                             "trace_gain_factor": 1.0, "used_trace_gain_factor": 1.0,
                             "scaled_trace": global_trace, "weight": TARGET_WEIGHTS[0]}}
    for axis, weight in zip(AXES, TARGET_WEIGHTS[1:], strict=True):
        if not paired[axis]:
            raise ValueError(f"No model-supported strict pairs for {axis} in current U")
        contrasts = np.stack(paired[axis])
        trace = _mean_diagonal(contrasts)
        if not np.isfinite(trace) or trace <= 0:
            raise ValueError(f"Degenerate current-U contrast kernel for {axis}")
        factor = np.sqrt(global_trace / trace)
        used_factor = factor if max_trace_scale is None else min(factor, max_trace_scale)
        references.append(contrasts * used_factor)
        details[axis] = {
            "reference_blocks": len(contrasts), "raw_trace": trace,
            "trace_gain_factor": float(factor), "used_trace_gain_factor": float(used_factor),
            "scaled_trace": float(trace * used_factor ** 2), "weight": weight,
            "ordered_pair_groups_sha256": stable_hash(left_right[axis]),
            "unique_candidate_rows_in_pairs": len({i for pair in left_right[axis] for level in pair for i in level}),
        }
    probabilities = np.concatenate([
        np.full(len(blocks), weight / len(blocks))
        for blocks, weight in zip(references, TARGET_WEIGHTS, strict=True)
    ])
    weighted_trace = sum(item["weight"] * item["scaled_trace"] for item in details.values())
    for item in details.values():
        item["effective_fraction_of_weighted_prior_trace"] = item["weight"] * item["scaled_trace"] / weighted_trace
    return np.concatenate(references), probabilities, details


def select_condition_contrast_ivr(bank, labeled, pool, public_conditions, *, batch_size=32,
                                  selected_candidate_positions=None, max_trace_scale=None):
    """Condition on L; greedily reduce fixed risk on U rows and strict U–U differences.

    The supplied raw bank must be ordered L then U and already use the
    protocol's shared q50 parameter sketch and original L333 endpoint scales.
    """
    labeled, pool = np.asarray(labeled), np.asarray(pool)
    reference_positions(labeled, pool, pool)
    if pool.max() >= len(public_conditions):
        raise ValueError("Public frame must contain every canonical candidate")
    bank = np.asarray(bank, dtype=np.float64)
    if bank.ndim != 3 or bank.shape[0:2] != (len(labeled) + len(pool), 2) or not np.isfinite(bank).all():
        raise ValueError("Expected a finite canonical L then U two-output bank")
    candidate = bank[len(labeled):]
    reference, weights, details = _build_target(candidate, pool, public_conditions, max_trace_scale=max_trace_scale)
    result = gradient_ivr(
        candidate, bank[:len(labeled)], reference, batch_size,
        prior_precision=1.0, observation_noise=np.eye(2), risk_weights=(0.5, 0.5),
        reference_weights=weights, selected_candidate_positions=selected_candidate_positions,
    )
    result["selected_canonical_indices"] = pool[result["selected_candidate_positions"]].tolist()
    result["audit"].update({
        "reference": "current_u_rows_and_strict_condition_differences",
        "reference_indices_ordered_sha256": stable_hash(pool.tolist()),
        "ordered_pool_sample_ids_sha256": stable_hash(public_conditions.iloc[pool].sample_id.tolist()),
        "reference_components": details, "max_trace_scale": max_trace_scale,
        "reference_previously_acquired_rows": 0,
        "labels_used": 0, "new_gradient_evaluations": 0,
    })
    return result
