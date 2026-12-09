import numpy as np
import pytest
from numpy.testing import assert_allclose

from research.numerical_al_v5_training_dynamics_20261208.scenario_rerank import (
    covariance_from_feedback, rank_menu, score_batch,
)


def test_expected_gain_matches_exact_correlated_scenario_enumeration():
    rng = np.random.default_rng(43)
    factors = rng.normal(size=(5, 2, 3))
    gap = rng.normal(size=(5, 2))
    cov = np.array([[1.0, 0.73], [0.73, 1.14]])
    scales = np.array([.226, .265])
    selected, reference = np.array([1]), np.array([0, 2, 3, 4])
    rho = .5
    got = score_batch(factors, selected, reference, gap, cov, rho, scales)
    jb = factors[1]
    cross = factors[reference] @ jb.T
    shift = np.sqrt(2) * np.linalg.cholesky(cov).T
    naive = []
    for draw in np.r_[shift, -shift]:
        label_residual = gap[1] * rho + draw
        update = (cross @ np.linalg.solve(np.eye(2) + jb @ jb.T, label_residual)) * scales
        naive.append((gap[reference] ** 2 - (gap[reference] - update) ** 2).mean())
    assert_allclose(got["gain"], np.mean(naive))


def test_feedback_covariance_and_reference_checks():
    rng = np.random.default_rng(6)
    features = rng.normal(size=(12, 2, 5))
    x = np.arange(6, dtype=float)
    cov = covariance_from_feedback(np.c_[x, x], 0.25, 0.05)
    assert np.linalg.eigvalsh(cov).min() >= .05
    predictor = rng.normal(size=(8, 2))
    choices = {"first": [0, 1], "second": [1, 3]}
    data = rank_menu(features, 4, choices, predictor, predictor + .1, cov, mean_mix=.5, endpoint_scale=[.226, .265])
    assert data["reference_pool_positions"] == [2, 4, 5, 6, 7]
    with pytest.raises(ValueError, match="Invalid candidate"):
        rank_menu(features, 4, {"first": [1, 1]}, predictor, predictor, cov, mean_mix=.5, endpoint_scale=[.226, .265])
