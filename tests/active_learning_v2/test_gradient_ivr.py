import json

import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve

from studies.active_learning.numerical.posterior import gradient_ivr
from studies.active_learning.numerical.ivr import (
    compare_references,
    reference_positions,
    select_gradient_ivr,
)


def test_stage_a_receipts_match_the_frozen_queue():
    from studies.active_learning.long_horizon.admission import _archive_rounds, _queue
    from studies.active_learning.numerical.states import check_inputs

    check_inputs()
    queue = _queue()
    assert len(set(queue["worklist"])) == 40
    for key in queue["worklist"]:
        method, seed = key.rsplit("-", 1)
        contracts, hashes, rounds = _archive_rounds(method, int(seed))
        run = json.loads(contracts["run_contract.json"])
        assert run["source_checkpoint_sha256"] == queue["anchor_checkpoint_sha256"][seed]
        assert (run["method"], run["seed"]) == (method, int(seed))
        assert len(hashes) == len(rounds) == 4
        assert [r["active_labels"] for r in rounds] == queue["budgets"]
        assert all(r["test_truth_access_count"] == 0 for r in rounds)


def direct_risk(bank_by_row, observed, reference, noise):
    dimension = next(iter(bank_by_row.values())).shape[-1]
    precision = np.eye(dimension)
    for row in observed:
        block = bank_by_row[row]
        precision += block.T @ np.linalg.solve(noise, block)
    root = cho_factor(precision, lower=True)
    return sum(
        np.trace(bank_by_row[row] @ cho_solve(root, bank_by_row[row].T)) / (2 * len(reference))
        for row in reference
    )


def test_initial_reference_replays_v3_b32_exactly():
    bank = np.random.default_rng(19).normal(size=(3330, 2, 6))
    rows = np.random.default_rng(17).permutation(3330)
    labeled, pool = rows[:333], rows[333:]
    direct_v3 = gradient_ivr(
        bank[333:], bank[:333], bank[333:], 32,
        prior_precision=1.0, observation_noise=np.eye(2), risk_weights=(0.5, 0.5),
    )
    results = compare_references(bank, labeled, pool, pool)
    for variant in ("current", "fixed"):
        result = results[variant]
        assert result["selected_candidate_positions"] == direct_v3["selected_candidate_positions"]
        assert np.array_equal(result["initial_scores"], direct_v3["initial_scores"])
        assert result["trace"] == direct_v3["trace"]
    assert results["batch_overlap"] == 32
    assert results["batch_jaccard"] == 1
    assert results["moment_difference_frobenius"] == 0
    assert len(set(results["cross_risk"].values())) == 1


@pytest.mark.parametrize("noise", (np.eye(2), np.array([[1.6, 0.35], [0.35, 0.45]])))
def test_cholesky_oracle_with_mixed_reference_and_candidate_order(noise):
    rows = [81, 12, 37, 28, 17, 48]
    bank = np.array([
        [[0.1, 1.1], [1.0, -0.2]], [[0.3, 0.1], [-0.1, 0.7]],
        [[1.2, 0.2], [0.2, 0.4]], [[0.1, 2.8], [0.0, 0.4]],
        [[0.3, -0.4], [0.6, -0.4]], [[1.7, -0.7], [1.2, -0.2]],
    ])
    known = dict(zip(rows, bank, strict=True))
    labeled, pool = rows[:2], rows[2:]
    fixed = [17, 12, 48, 28, 37]
    assert reference_positions(labeled, pool, fixed).tolist() == [4, 1, 5, 3, 2]
    for reference in (pool, fixed):
        result = select_gradient_ivr(
            bank, labeled, pool, fixed_reference=reference if reference == fixed else None,
            observation_noise=noise, batch_size=3,
        )
        observed, available = labeled.copy(), pool.copy()
        for step, trace in enumerate(result["trace"]):
            before = direct_risk(known, observed, reference, noise)
            after_by_row = [direct_risk(known, observed + [row], reference, noise) for row in available]
            gains = before - np.array(after_by_row)
            winner_position = int(np.argmax(gains))
            if step == 0:
                np.testing.assert_allclose(result["initial_scores"], gains, rtol=1e-12)
            winner = available.pop(winner_position)
            assert result["selected_canonical_indices"][step] == winner
            assert trace["risk_before"] == pytest.approx(before)
            assert trace["risk_after"] == pytest.approx(after_by_row[winner_position])
            assert trace["score"] == pytest.approx(gains[winner_position])
            observed.append(winner)
    comparison = compare_references(bank, labeled, pool, fixed, batch_size=3)
    for batch_name in ("current", "fixed"):
        selected = comparison[batch_name]["selected_canonical_indices"]
        for target_name, target in (("current", pool), ("fixed", fixed)):
            risk = comparison["cross_risk"][f"{batch_name}_batch_{target_name}_reference"]
            assert risk == pytest.approx(direct_risk(known, labeled + selected, target, np.eye(2)))
    values = bank[reference_positions(labeled, pool, fixed)]
    flat = values.reshape(-1, 2)
    np.testing.assert_allclose(comparison["moment_spectrum_fixed"], np.linalg.eigvalsh(flat.T @ flat / len(flat)))


def test_reference_identity_persists_when_an_acquired_row_moves_to_labeled():
    bank = np.ones((5, 2, 3))
    fixed = [20, 30, 40, 50]
    start = select_gradient_ivr(bank, [10], fixed, fixed_reference=fixed, batch_size=1)
    restart = select_gradient_ivr(bank, [10, 20], [30, 40, 50], fixed_reference=fixed, batch_size=3)
    for field in ("reference_indices_ordered_sha256", "reference_per_row_weight"):
        assert restart["audit"][field] == start["audit"][field]
    assert restart["audit"]["reference_previously_acquired_rows"] == 1
    assert restart["selected_canonical_indices"] == [30, 40, 50]


@pytest.mark.parametrize("labeled,pool,fixed", [
    ([1, 2], [2, 3], [2, 3]), ([0], [1, 2], [0, 2]), ([0], [1, 2], [1, 2, 3]),
    ([0], [1, 2], [1, 2, 1]), ([0], [1, 2], [1.0, 2.0]),
])
def test_invalid_reference_map_fails(labeled, pool, fixed):
    with pytest.raises(ValueError):
        select_gradient_ivr(np.ones((len(labeled) + len(pool), 2, 3)), labeled, pool,
                            fixed_reference=fixed, batch_size=1)


def test_gradient_noise_prior_rescaling_changes_risk_units_only():
    bank = np.random.default_rng(9).normal(size=(12, 2, 5))
    reference = bank[1:9]
    noise = np.array([[0.9, -0.12], [-0.12, 0.6]])
    a, b = 2.0, 3.0
    original = gradient_ivr(bank[4:], bank[:4], reference, 4, prior_precision=1.0,
                            observation_noise=noise, risk_weights=(0.5, 0.5))
    rescaled = gradient_ivr(a * bank[4:], a * bank[:4], a * reference, 4, prior_precision=a**2 / b,
                            observation_noise=b * noise, risk_weights=(0.5, 0.5))
    assert original["selected_candidate_positions"] == rescaled["selected_candidate_positions"]
    np.testing.assert_allclose(b * original["initial_scores"], rescaled["initial_scores"], rtol=1e-12)
    assert rescaled["audit"]["final_risk"] == pytest.approx(b * original["audit"]["final_risk"])
