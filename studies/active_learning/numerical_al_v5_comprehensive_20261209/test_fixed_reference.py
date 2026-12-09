"""Independent risk and coverage oracles for the historical production selectors."""

from types import SimpleNamespace
import time

import numpy as np
import pandas as pd
import pytest

from studies.active_learning.numerical_al_v2_20261127 import posterior, run_cuda
from studies.active_learning.numerical_al_v4_method_improvement_20261202.facility import select_latent_facility
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr
from studies.active_learning.numerical_al_v5_comprehensive_20261209.analyze_fixed_reference import aggregate
from studies.active_learning.numerical_al_v5_comprehensive_20261209.run_fixed_reference import (
    archive_bank_patch, budget_round, check_deadline,
)


def direct_ivr(labeled, candidates, reference, noise, weights, batch_size, prior_scale=1.0):
    """Independent full precision solve for every legal candidate at each step."""
    observation_precision = np.linalg.inv(noise)
    dim = labeled.shape[-1]
    precision = prior_scale * np.eye(dim)
    for jacobian in labeled:
        precision += jacobian.T @ observation_precision @ jacobian
    moment = sum(j.T @ np.diag(weights) @ j for j in reference) / len(reference)
    additions = [j.T @ observation_precision @ j for j in candidates]
    selected = []
    scores = []
    for _ in range(batch_size):
        prior_risk = np.trace(np.linalg.solve(precision, moment))
        reduction = np.asarray([prior_risk - np.trace(np.linalg.solve(precision + update, moment))
                                for update in additions])
        scores.append(reduction.copy())
        reduction[selected] = -np.inf
        best = int(np.argmax(reduction))
        selected.append(best)
        precision += additions[best]
    return selected, scores[0], np.trace(np.linalg.solve(precision, moment))


def test_fixed_reference_canonical_mapping_and_rank_two_update():
    rng = np.random.default_rng(2229)
    labeled = np.array([108, 42, 77])
    pool = np.array([901, 5, 840, 32, 1])
    reference = np.array([32, 77, 1, 108, 901, 5, 840])
    bank = rng.normal(size=(8, 2, 6)) * np.array([1.0, 2.5])[None, :, None]
    noise = np.array([[1.3, 0.4], [0.4, 0.8]])
    reference_rows = [6, 2, 7, 0, 3, 4, 5]
    oracle = direct_ivr(bank[:3], bank[3:], bank[reference_rows], noise, (0.5, 0.5), 3)
    choice = select_gradient_ivr(bank, labeled, pool, fixed_reference=reference, batch_size=3, observation_noise=noise)
    assert choice["selected_candidate_positions"] == oracle[0]
    np.testing.assert_allclose(choice["initial_scores"], oracle[1], rtol=1e-12, atol=1e-12)
    assert choice["audit"]["final_risk"] == pytest.approx(oracle[2], abs=1e-12)
    assert choice["audit"]["reference_previously_acquired_rows"] == 2
    assert all(index in pool for index in choice["selected_canonical_indices"])
    with pytest.raises(ValueError, match="every current candidate"):
        select_gradient_ivr(bank, labeled, pool, fixed_reference=reference[:-1], batch_size=3)
    with pytest.raises(ValueError, match="outside"):
        select_gradient_ivr(bank, labeled, pool, fixed_reference=[*reference, 3001], batch_size=3)
    current = select_gradient_ivr(bank, labeled, pool, batch_size=3)
    initial_fixed = select_gradient_ivr(bank, labeled, pool, fixed_reference=pool, batch_size=3)
    assert current["selected_candidate_positions"] == initial_fixed["selected_candidate_positions"]
    np.testing.assert_array_equal(current["initial_scores"], initial_fixed["initial_scores"])


def test_scalar_noise_is_prior_rescaling_not_new_structure():
    bank = np.random.default_rng(333).normal(size=(12, 2, 4))
    labeled, pool = bank[:4], bank[4:]
    scalar = 3.4
    a = posterior.gradient_ivr(pool, labeled, pool, 4, prior_precision=1.0,
                               observation_noise=scalar * np.eye(2), risk_weights=(0.5, 0.5))
    b = posterior.gradient_ivr(pool, labeled, pool, 4, prior_precision=scalar,
                               observation_noise=np.eye(2), risk_weights=(0.5, 0.5))
    assert a["selected_candidate_positions"] == b["selected_candidate_positions"]
    np.testing.assert_allclose(a["initial_scores"], scalar * b["initial_scores"], rtol=1e-13, atol=1e-13)
    assert a["audit"]["final_risk"] == pytest.approx(scalar * b["audit"]["final_risk"])


def test_facility_fixed_and_current_identity_with_exact_duplicate_ties():
    labeled = [44, 71]
    pool = [9, 103, 608, 77]
    # Current-U positions 0 and 1 are duplicates. Canonical reference order
    # intentionally differs from candidate order and interleaves acquired rows.
    latent = np.array([[0.0], [4.0], [2.0], [2.0], [7.0], [8.0]])
    reference = [77, 71, 9, 44, 608, 103]
    distances = np.square(latent - latent.T)
    nearest = distances[2:, :2].min(axis=1)
    picks = []
    for _ in range(4):
        candidate_costs = np.minimum(nearest[:, None], distances[2:, 2:]).mean(axis=0)
        candidate_costs[picks] = np.inf
        pick = int(np.argmin(candidate_costs))
        picks.append(pick)
        nearest = np.minimum(nearest, distances[2:, 2 + pick])
    current = select_latent_facility(latent, labeled, pool, 4)
    fixed = select_latent_facility(latent, labeled, pool, 4, reference_indices=reference)
    np.testing.assert_array_equal(current.selected_pool_positions, picks)
    np.testing.assert_array_equal(fixed.selected_pool_positions, picks)
    np.testing.assert_allclose(fixed.initial_scores, current.initial_scores * 4 / 6, rtol=1e-15, atol=1e-15)
    assert current.initial_scores[0] == current.initial_scores[1]
    assert picks.index(0) < picks.index(1)
    assert fixed.audit["coverage_cost_before"] == pytest.approx(current.audit["coverage_cost_before"] * 4 / 6)
    assert fixed.audit["coverage_cost_after"] == current.audit["coverage_cost_after"] == 0


def test_archive_modifier_only_admits_exact_checkpoint_order_and_mapping():
    context = SimpleNamespace(seed=157)
    admitted = {"labeled": np.array([17, 6]), "pool": np.array([4, 3, 7]),
                "fit": {"checkpoint_sha256": "known"}}
    bank = np.random.default_rng(525).normal(size=(5, 2, 512)).astype(np.float32)
    mapping = (512, 4000194)
    with archive_bank_patch(context, admitted, bank, "source_np_sha"):
        recovered, reused, backend = run_cuda.current_gradient_bank(
            None, context, np.array([17, 6, 4, 3, 7]), mapping, "known")
        assert recovered is bank and reused
        assert backend["archive_normalized_bank_sha256"] == "source_np_sha"
        with pytest.raises(RuntimeError, match="only"):
            run_cuda.current_gradient_bank(None, context, np.array([17, 6, 4, 7, 3]), mapping, "known")
        with pytest.raises(RuntimeError, match="only"):
            run_cuda.current_gradient_bank(None, context, np.array([17, 6, 4, 3, 7]), mapping, "stale")
    assert tuple(map(budget_round, (333, 1229, 1325, 1485))) == (0, 28, 31, 36)


def test_registered_deadline_and_unsmoothed_aulc():
    check_deadline(SimpleNamespace(deadline_unix=None))
    with pytest.raises(TimeoutError):
        check_deadline(SimpleNamespace(deadline_unix=time.time()))
    actual = {
        "current_ivr": (0.5, 0.4, 0.6),
        "fixed_ivr": (0.5, 0.4, 0.3),
    }
    rows = [{"seed": 157, "method": name, "budget": budget, "combined_normalized_rmse": value}
            for name, curve in actual.items()
            for budget, value in zip((333, 365, 397), curve, strict=True)]
    paired, summary = aggregate(pd.DataFrame(rows), [(333, 397)])
    assert paired.current_aulc.iloc[0] == pytest.approx(0.475)
    assert paired.fixed_aulc.iloc[0] == pytest.approx(0.400)
    assert summary.mean_fixed_minus_current_aulc.iloc[0] == pytest.approx(-0.075)
