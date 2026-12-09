import numpy as np
import pytest

from research.numerical_al_v5_training_dynamics_20261208 import selectors as s


def direct_risk(bank, labeled_count, selected):
    flat = bank[:labeled_count].reshape(-1, bank.shape[-1])
    extra = bank[labeled_count:][selected].reshape(-1, bank.shape[-1])
    reference = bank[labeled_count:].reshape(-1, bank.shape[-1])
    inverse = np.linalg.solve(np.eye(bank.shape[-1]) + flat.T @ flat + extra.T @ extra, reference.T)
    return float((reference.T * inverse).sum() / len(reference))


@pytest.fixture
def state():
    rng = np.random.default_rng(1964)
    labeled = np.array([77, 3, 24, 8, 43])
    pool = np.array([0, 60, 31, 93, 66, 83, 37, 2, 18, 55, 90])
    bank = rng.normal(size=(len(labeled) + len(pool), 2, 6))
    return bank, labeled, pool


def test_trajectory_algorithms_use_their_own_conditioning(state):
    bank, labeled, pool = state
    banks = [bank, np.flip(bank, axis=0).copy() * 8]
    scaled, _ = s.trajectory_banks(banks, labeled, pool)
    np.testing.assert_allclose([np.sum(a**2) for a in scaled], np.sum(scaled[-1]**2))
    joined = np.concatenate(scaled, axis=-1) / np.sqrt(len(scaled))
    for method, evaluation in (
        ("trajectory_kernel", lambda p: direct_risk(joined, len(labeled), p)),
        ("trajectory_marginal", lambda p: np.mean([direct_risk(x, len(labeled), p) for x in scaled])),
    ):
        result = s.trajectory_ivr(method, banks, labeled, pool, batch_size=4)
        chosen = []
        for step in result["trace"]:
            target = step["candidate_position"]
            best = min(evaluation([*chosen, p]) for p in range(len(pool)) if p not in chosen)
            assert evaluation([*chosen, target]) == pytest.approx(best)
            assert step["risk_before"] == pytest.approx(evaluation(chosen))
            chosen.append(target)
        assert result["selected_canonical_indices"] == pool[chosen].tolist()


def test_identical_checkpoints_reduce_to_ordinary_ivr(state):
    bank, labeled, pool = state
    a0 = s.select_gradient_ivr(bank, labeled, pool, batch_size=4)
    for method in ("trajectory_kernel", "trajectory_marginal"):
        result = s.trajectory_ivr(method, [bank, bank], labeled, pool, batch_size=4)
        assert result["selected_canonical_indices"] == a0["selected_canonical_indices"]
        np.testing.assert_allclose(result["initial_scores"], a0["initial_scores"], atol=1e-12)


def test_swap_optimum_does_not_increase_risk(state):
    bank, labeled, pool = state
    greedy = s.select_gradient_ivr(bank, labeled, pool, batch_size=4)
    result = s.reoptimize_batch(bank, labeled, pool, greedy, passes=10)
    chosen = result["selected_candidate_positions"]
    after = direct_risk(bank, len(labeled), chosen)
    assert after == pytest.approx(result["audit"]["final_risk"])
    assert after <= greedy["audit"]["final_risk"] + 1e-12
    for index in range(len(chosen)):
        for alternative in set(range(len(pool))) - set(chosen):
            assert after <= direct_risk(bank, len(labeled), [*chosen[:index], alternative, *chosen[index + 1:]]) + 1e-10


def test_reject_ambiguous_support_and_degenerate_checkpoints(state):
    bank, labeled, pool = state
    with pytest.raises(ValueError, match="disjoint"):
        s.trajectory_ivr("trajectory_kernel", [bank], labeled, np.r_[labeled[0], pool[1:]], batch_size=4)
    with pytest.raises(ValueError, match="Degenerate"):
        s.trajectory_ivr("trajectory_marginal", [np.zeros_like(bank)], labeled, pool, batch_size=4)
