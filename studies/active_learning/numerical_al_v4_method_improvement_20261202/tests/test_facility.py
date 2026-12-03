import numpy as np
import pytest

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from studies.active_learning.numerical_al_v4_method_improvement_20261202.facility import (
    select_facility,
    select_latent_facility,
)


def naive_greedy(labeled, pool, reference, unit_weights, batch_size):
    """Independent center-set cost recomputation in the supplied coordinates."""
    def cost(centers):
        return sum(weight * min(sum((value - center) ** 2) for center in centers)
                   for value, weight in zip(reference, unit_weights))

    current = labeled.tolist()
    available = list(range(len(pool)))
    score_history, selected, costs = [], [], [cost(current)]
    for _ in range(batch_size):
        scores = np.full(len(pool), np.nan)
        for point in available:
            scores[point] = costs[-1] - cost([*current, pool[point]])
        point = available[int(np.argmax(scores[available]))]
        current.append(pool[point])
        costs.append(cost(current))
        available.remove(point)
        selected.append(point)
        score_history.append(scores)
    return selected, costs, score_history


def test_analytic_marginal_gains_and_tie_order():
    latent = np.array([[0.0], [4.0], [4.0], [4.0], [6.0]])
    result = select_latent_facility(latent, [9], [8, 2, 6, 1], 4)
    assert result.selected_pool_positions.tolist() == [0, 3, 1, 2]
    np.testing.assert_array_equal(result.initial_scores, [20, 20, 20, 18])
    np.testing.assert_array_equal(result.nearest_before, [16, 16, 16, 36])
    np.testing.assert_array_equal(result.nearest_after, [0, 0, 0, 0])
    assert [step["marginal_gain"] for step in result.trace] == [20, 1, 0, 0]
    assert [step["coverage_cost_after"] for step in result.trace] == [1, 0, 0, 0]


def test_fixed_reference_order_includes_previous_acquisitions_as_centers_only():
    latent = np.array([[0.0], [4.0], [1.0], [3.0], [7.0]])
    labeled, pool, reference = [7, 10], [4, 2, 9], [2, 10, 9, 4]
    result = select_latent_facility(latent, labeled, pool, 3, reference)
    np.testing.assert_array_equal(result.nearest_before, [1, 0, 9, 1])
    assert result.selected_pool_positions.tolist() == [2, 0, 1]
    assert set(np.asarray(pool)[result.selected_pool_positions]) == set(pool)
    assert result.audit["reference_indices_ordered_hash"] == stable_hash(reference)
    np.testing.assert_array_equal(result.nearest_after, np.zeros(4))
    current = select_latent_facility(latent, labeled, pool, 3)
    fixed_equal_u = select_latent_facility(latent, labeled, pool, 3, pool)
    np.testing.assert_array_equal(fixed_equal_u.initial_scores, current.initial_scores)
    np.testing.assert_array_equal(fixed_equal_u.selected_pool_positions, current.selected_pool_positions)


def test_uniform_u0_and_u_are_same_greedy_batch_with_exact_score_rescaling():
    rng = np.random.default_rng(522)
    bank = rng.normal(size=(50, 128))
    labeled, pool = np.arange(16), np.arange(16, 50)
    reference = rng.permutation(np.arange(8, 50))
    current = select_latent_facility(bank, labeled, pool, 32)
    fixed = select_latent_facility(bank, labeled, pool, 32, reference)
    assert fixed.audit["reference_rows"] == 42
    assert fixed.audit["computed_reference_rows"] == 34
    np.testing.assert_array_equal(fixed.selected_pool_positions, current.selected_pool_positions)
    np.testing.assert_array_equal(fixed.initial_scores, current.initial_scores * (34 / 42))
    np.testing.assert_array_equal(fixed.nearest_before[reference < 16], np.zeros(8))
    for a, b in zip(fixed.trace, current.trace):
        assert a["marginal_gain"] == b["marginal_gain"] * (34 / 42)


def test_optimized_matches_naive_with_weighted_reference_and_diminishing_returns():
    rng = np.random.default_rng(11)
    labeled = rng.normal(size=(4, 3))
    pool = rng.normal(size=(13, 3))
    reference = rng.normal(size=(21, 3))
    weights = np.arange(1, len(reference) + 1, dtype=np.float64)
    expected_points, expected_costs, scores = naive_greedy(labeled, pool, reference, weights / weights.sum(), 7)
    to_labeled = np.square(reference[:, None, :] - labeled).sum(axis=-1)
    to_candidates = np.square(reference[:, None, :] - pool).sum(axis=-1)
    for block_size in (1, 4, 256):
        result = select_facility(to_labeled, to_candidates, 7, weights=weights, block_size=block_size)
        np.testing.assert_array_equal(result.selected_pool_positions, expected_points)
        np.testing.assert_allclose(result.initial_scores, scores[0], atol=1e-14)
        np.testing.assert_allclose([row["coverage_cost_before"] for row in result.trace], expected_costs[:-1])
        np.testing.assert_allclose([row["coverage_cost_after"] for row in result.trace], expected_costs[1:])
        np.testing.assert_allclose([row["marginal_gain"] for row in result.trace], -np.diff(expected_costs))
        assert np.all(np.diff(expected_costs) <= 0)
        for earlier, later in zip(scores, scores[1:]):
            still_available = np.isfinite(later)
            assert np.all(earlier[still_available] + 1e-14 >= later[still_available])


def test_all_equal_and_empty_candidate_boundaries():
    latent = np.tile(np.random.default_rng(2).normal(size=128), (33, 1))
    result = select_latent_facility(latent, [40], np.arange(32), 32)
    np.testing.assert_array_equal(result.selected_pool_positions, np.arange(32))
    np.testing.assert_array_equal(result.initial_scores, np.zeros(32))
    np.testing.assert_array_equal(result.nearest_before, np.zeros(32))
    empty = select_latent_facility(latent[:1], [40], [], 0)
    assert empty.trace == ()
    assert empty.selected_pool_positions.size == 0
    assert empty.audit["coverage_cost_after"] == 0
    empty_fixed = select_latent_facility(latent[:1], [40], [], 0, [40])
    np.testing.assert_array_equal(empty_fixed.nearest_before, [0])
    with pytest.raises(ValueError, match="batch size"):
        select_latent_facility(latent[:1], [40], [], 1)


@pytest.mark.parametrize("labeled,pool,reference", [
    ([0], [0, 2], None), ([0], [1, 1], None), ([-1], [1, 2], None),
    ([0.0], [1, 2], None), ([0], [1, 2], [1, 3]), ([0], [1, 2], [1, 1]),
])
def test_invalid_bank_or_reference_is_rejected(labeled, pool, reference):
    with pytest.raises(ValueError):
        select_latent_facility(np.zeros((3, 1)), labeled, pool, 1, reference)


@pytest.mark.parametrize("weights", [[0, 0], [1, -1], [1, np.nan], [1]])
def test_invalid_reference_weights_are_rejected(weights):
    with pytest.raises(ValueError, match="weights"):
        select_facility([[0], [1]], [[1], [0]], 1, weights=weights)
