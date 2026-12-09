"""Label-free trajectory and fixed-objective batch selection on ordered q50 banks."""
from __future__ import annotations

import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr

from studies.active_learning.numerical_al_v2_20261127 import posterior as p
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import (
    reference_positions,
    select_gradient_ivr,
)


def trajectory_banks(banks, labeled, pool):
    """Normalize each kernel's joint trace to the best checkpoint's trace."""
    reference_positions(labeled, pool, pool)
    arrays = [p._blocks(bank, "checkpoint bank") for bank in banks]
    if not arrays or any(len(a) != len(labeled) + len(pool) for a in arrays):
        raise ValueError("Each checkpoint bank must bind the same ordered L then U")
    traces = np.array([np.sum(a * a) / (2 * len(a)) for a in arrays])
    if not np.isfinite(traces).all() or np.any(traces <= 0):
        raise ValueError("Degenerate checkpoint trace")
    scales = np.sqrt(traces[-1] / traces)
    return [a * s for a, s in zip(arrays, scales)], traces.tolist()


def marginal_ivr(banks, labeled_count, batch_size):
    """A2 integrates a separate conditional risk reduction for each checkpoint."""
    units = np.eye(2)
    states = []
    for bank in banks:
        dimension = bank.shape[-1]
        candidate = p.gradient_posterior_factors(
            bank[labeled_count:], bank[:labeled_count], prior_precision=1.0, observation_noise=units,
        )
        moment = p._reference_moment(candidate, units / 2, np.full(len(candidate), 1 / len(candidate)))
        states.append((candidate, moment, np.eye(dimension), candidate.copy(), candidate @ moment))
    p._validate_batch_size(batch_size, len(states[0][0]))
    available = np.ones(len(states[0][0]), dtype=bool)
    picked, trace = [], []
    initial = float(np.mean([np.trace(state[1]) for state in states]))
    previous = initial
    for step in range(batch_size):
        scores = np.mean(
            [p._conditional_scores(c, q, h, units) for c, _, _, q, h in states], axis=0,
        )
        if step == 0:
            singleton = scores.copy()
        winner = int(np.argmax(np.where(available, scores, -np.inf)))
        available[winner] = False
        picked.append(winner)
        for candidate, _, covariance, q, h in states:
            p._update(winner, candidate, covariance, q, h, units)
        risk = float(np.mean([np.einsum("ij,ji->", s, m) for _, m, s, _, _ in states]))
        if not np.isclose(previous - risk, scores[winner], atol=1e-11 * initial, rtol=1e-7):
            raise FloatingPointError("A2 marginal disagrees with conditional risk")
        trace.append({"candidate_position": winner, "score": float(scores[winner]),
                      "risk_before": previous, "risk_after": risk})
        previous = risk
    errors = []
    for candidate, _, covariance, _, _ in states:
        chosen = candidate[picked].reshape(-1, candidate.shape[-1])
        identity = np.eye(candidate.shape[-1])
        direct = cho_solve(cho_factor(identity + chosen.T @ chosen, lower=True), identity)
        if not np.allclose(covariance, direct, atol=1e-9, rtol=1e-7):
            raise FloatingPointError("A2 posterior disagrees with direct solve")
        errors.append(float(np.max(np.abs(covariance - direct))))
    return {"selected_candidate_positions": picked, "initial_scores": singleton, "trace": trace,
            "audit": {"initial_risk": initial, "final_risk": previous,
                      "direct_covariance_max_error_by_checkpoint": errors}}


def trajectory_ivr(method, banks, labeled, pool, *, batch_size=32):
    """Methods take only checkpoint banks in the same externally verified order."""
    started = time.perf_counter()
    scaled, traces = trajectory_banks(banks, labeled, pool)
    if method == "trajectory_kernel":
        result = select_gradient_ivr(
            np.concatenate(scaled, axis=-1) / np.sqrt(len(scaled)), labeled, pool, batch_size=batch_size,
        )
    elif method == "trajectory_marginal":
        result = marginal_ivr(scaled, len(labeled), batch_size)
    else:
        raise ValueError(f"Unknown trajectory selector: {method}")
    result["selected_canonical_indices"] = np.asarray(pool)[result["selected_candidate_positions"]].tolist()
    result["audit"].update(checkpoint_mean_diagonal=traces,
                           total_sketch_dimension=sum(a.shape[-1] for a in scaled),
                           elapsed_seconds=time.perf_counter() - started)
    return result


def _conditioned_scores(candidate, moment, slots):
    dimension = candidate.shape[-1]
    design = candidate[slots].reshape(-1, dimension)
    # Use observation-space Woodbury to avoid one feature-space inverse per removal.
    factor = cho_factor(np.eye(len(design)) + design @ design.T, lower=True)
    flat = candidate.reshape(-1, dimension)
    q = flat - cho_solve(factor, design @ flat.T).T @ design
    q = q.reshape(candidate.shape)
    return p._conditional_scores(candidate, q, q @ moment, np.eye(2))


def reoptimize_batch(bank, labeled, pool, greedy, *, passes=1, tolerance=1e-10):
    """Test every replacement for each position with exact leave-one-out marginals."""
    started = time.perf_counter()
    reference_positions(labeled, pool, pool)
    blocks = p._blocks(bank, "bank")
    if len(blocks) != len(labeled) + len(pool):
        raise ValueError("Expected one bank ordered as labeled then pool")
    candidate = p.gradient_posterior_factors(
        blocks[len(labeled):], blocks[:len(labeled)], prior_precision=1.0, observation_noise=np.eye(2),
    )
    moment = p._reference_moment(candidate, np.eye(2) / 2, np.full(len(pool), 1 / len(pool)))
    picked = list(greedy["selected_candidate_positions"])
    moves = []
    for sweep in range(passes):
        move_count = len(moves)
        for slot, removed in enumerate(picked):
            keep = picked[:slot] + picked[slot + 1:]
            scores = _conditioned_scores(candidate, moment, keep)
            scores[keep] = -np.inf
            added = int(np.argmax(scores))
            gain = float(scores[added] - scores[removed])
            if gain > tolerance:
                picked[slot] = added
                moves.append({"sweep": sweep + 1, "slot": slot, "removed": removed,
                              "added": added, "risk_decrease": gain})
        if len(moves) == move_count:
            break
    result = select_gradient_ivr(blocks, labeled, pool, batch_size=len(picked),
                                 selected_candidate_positions=picked)
    before = greedy["audit"]["final_risk"]
    after = result["audit"]["final_risk"]
    if not np.isclose(before - after, sum(m["risk_decrease"] for m in moves), atol=1e-9, rtol=1e-7):
        raise FloatingPointError("Reoptimized batch objective disagrees with recomputed risk")
    result["audit"].update(greedy_final_risk=before, swaps=moves, improvement_absolute=before - after,
                           elapsed_seconds=time.perf_counter() - started)
    return result


def kernel_diagnostics(banks, labeled, pool, *, batch_size=32):
    """CKA and effective rank on the same fixed sample, with stage-wise B32 comparisons."""
    scaled, _ = trajectory_banks(banks, labeled, pool)
    features = [a.reshape(-1, a.shape[-1]) for a in scaled]
    features = [a - a.mean(axis=0) for a in features]
    norm = [np.linalg.norm(a.T @ a) for a in features]
    if min(norm) <= 0:
        raise ValueError("Centered kernel is degenerate")
    choices = [select_gradient_ivr(a, labeled, pool, batch_size=batch_size) for a in scaled]
    best = choices[-1]
    rows = []
    for a, n, choice, raw in zip(features, norm, choices, scaled):
        rows.append({
            "cka_to_best": float(np.linalg.norm(a.T @ features[-1]) ** 2 / (n * norm[-1])),
            "effective_rank": p.factor_diagnostics(raw)["effective_rank"],
            "singleton_spearman_to_best": float(spearmanr(choice["initial_scores"], best["initial_scores"]).statistic),
            "overlap_to_best": len(set(choice["selected_candidate_positions"]) & set(best["selected_candidate_positions"])),
        })
    return rows
