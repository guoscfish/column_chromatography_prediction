"""Current-U and Fixed-U0 selection on the V3 two-output Jacobian bank."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from src.qgeognn_al.active_learning_v2.protocol import stable_hash

from ..numerical_al_v2_20261127.posterior import gradient_ivr


REFERENCE_SCORE_RTOL = 1e-10
REFERENCE_SCORE_ATOL = 1e-12


def _indices(values, name, *, allow_empty=False):
    indices = np.asarray(values)
    if indices.ndim != 1 or (not allow_empty and not len(indices)):
        raise ValueError(f"{name} must be a one-dimensional canonical index vector")
    if len(indices) and (
        indices.dtype.kind not in "iu"
        or np.any(indices < 0)
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError(f"{name} must contain unique nonnegative integer indices")
    return indices


def reference_positions(labeled, pool, reference):
    """Return reference positions in the supplied L-then-U bank order."""
    labeled = _indices(labeled, "labeled", allow_empty=True)
    pool = _indices(pool, "pool")
    reference = _indices(reference, "reference")
    joint_positions = {int(index): position for position, index in enumerate(labeled)}
    if any(int(index) in joint_positions for index in pool):
        raise ValueError("labeled and pool indices must be disjoint")
    joint_positions.update((int(index), position) for position, index in enumerate(pool, len(labeled)))
    try:
        return np.asarray([joint_positions[int(index)] for index in reference], dtype=np.intp)
    except KeyError as error:
        raise ValueError(f"reference index {error.args[0]} is outside the L/U bank") from error


def select_gradient_ivr(
    bank, labeled, pool, *, fixed_reference=None, batch_size=32, observation_noise=None,
    selected_candidate_positions=None,
):
    """Select or replay a batch from current U, integrating over U or ordered seed U0.

    The caller binds the bank to its source checkpoint and the L/U row order,
    and supplies the original sealed U0 when using the fixed reference. The
    bank already uses the seed's V3 L333 endpoint scales and shared sketch.
    """
    labeled = np.asarray(labeled)
    pool = np.asarray(pool)
    reference = pool if fixed_reference is None else np.asarray(fixed_reference)
    positions = reference_positions(labeled, pool, reference)
    if fixed_reference is not None and not set(pool.tolist()).issubset(reference.tolist()):
        raise ValueError("fixed U0 must contain every current candidate")
    bank = np.asarray(bank)
    if bank.ndim != 3 or len(bank) != len(labeled) + len(pool):
        raise ValueError("the bank must contain all labeled rows followed by all pool rows")
    candidate = bank[len(labeled):]
    reference_bank = candidate if np.array_equal(reference, pool) else bank[positions]
    result = gradient_ivr(
        candidate, bank[:len(labeled)], reference_bank, batch_size,
        prior_precision=1.0, observation_noise=np.eye(2) if observation_noise is None else observation_noise,
        risk_weights=(0.5, 0.5), selected_candidate_positions=selected_candidate_positions,
    )
    result["selected_canonical_indices"] = pool[result["selected_candidate_positions"]].tolist()
    result["audit"].update({
        "reference": "current_u" if fixed_reference is None else "fixed_u0",
        "reference_indices_ordered_sha256": stable_hash(reference.tolist()),
        "reference_per_row_weight": 1.0 / len(reference),
        "reference_previously_acquired_rows": int(np.count_nonzero(positions < len(labeled))),
    })
    return result


def compare_references(bank, labeled, pool, fixed_reference, *, batch_size=32):
    """Replay both greedy batches under both targets and compare their raw risk moments."""
    current = select_gradient_ivr(bank, labeled, pool, batch_size=batch_size)
    fixed = select_gradient_ivr(bank, labeled, pool, fixed_reference=fixed_reference, batch_size=batch_size)
    current_set = set(current["selected_canonical_indices"])
    fixed_set = set(fixed["selected_canonical_indices"])
    equal_reference_order = np.array_equal(pool, fixed_reference)
    if equal_reference_order and (
        current["selected_canonical_indices"] != fixed["selected_canonical_indices"]
        or not np.allclose(
            current["initial_scores"], fixed["initial_scores"],
            atol=REFERENCE_SCORE_ATOL, rtol=REFERENCE_SCORE_RTOL,
        )
    ):
        raise RuntimeError("Current-U and Fixed-U0 differ on the common reference state")

    cross_risk = {
        "current_batch_current_reference": current["audit"]["final_risk"],
        "fixed_batch_fixed_reference": fixed["audit"]["final_risk"],
    }
    if current["selected_candidate_positions"] == fixed["selected_candidate_positions"]:
        cross_risk["fixed_batch_current_reference"] = current["audit"]["final_risk"]
        cross_risk["current_batch_fixed_reference"] = fixed["audit"]["final_risk"]
    else:
        for batch_name, batch, target_name, reference in (
            ("fixed", fixed, "current", None), ("current", current, "fixed", fixed_reference),
        ):
            replay = select_gradient_ivr(
                bank, labeled, pool, fixed_reference=reference, batch_size=batch_size,
                selected_candidate_positions=batch["selected_candidate_positions"],
            )
            cross_risk[f"{batch_name}_batch_{target_name}_reference"] = replay["audit"]["final_risk"]

    positions = reference_positions(labeled, pool, fixed_reference)
    bank = np.asarray(bank, dtype=np.float64)

    def moment(blocks):
        flat = blocks.reshape(-1, bank.shape[-1])
        return (flat.T @ flat) / len(flat)

    current_moment = moment(bank[len(labeled):])
    fixed_moment = current_moment if equal_reference_order else moment(bank[positions])
    left, right = current["initial_scores"], fixed["initial_scores"]
    correlation = float(spearmanr(left, right).statistic) if np.ptp(left) and np.ptp(right) else None
    return {
        "current": current,
        "fixed": fixed,
        "batch_overlap": len(current_set & fixed_set),
        "batch_jaccard": len(current_set & fixed_set) / len(current_set | fixed_set),
        "singleton_spearman": correlation,
        "max_absolute_singleton_score_delta": float(np.abs(left - right).max()),
        "cross_risk": cross_risk,
        "moment_spectrum_current": np.linalg.eigvalsh(current_moment).tolist(),
        "moment_spectrum_fixed": np.linalg.eigvalsh(fixed_moment).tolist(),
        "moment_difference_frobenius": float(np.linalg.norm(current_moment - fixed_moment)),
    }
