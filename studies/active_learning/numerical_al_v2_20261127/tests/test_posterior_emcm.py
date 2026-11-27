from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import block_diag

from studies.active_learning.numerical_al_v2_20261127.emcm import (
    emcm_mse, emcm_quantile, quantile_loss_output_gradient,
)
from studies.active_learning.numerical_al_v2_20261127.posterior import (
    ensemble_factors, factor_diagnostics, fixed_rms_gradient_blocks, gaussian_epig_scores,
    gradient_ivr, gradient_posterior_factors, latent_blr, posterior_ivr, qbc_scores,
    unit_noise_block_ivr,
)


def _direct_risk(blocks, reference, prior, noise, loss, probabilities):
    precision = prior + sum(
        (block.T @ np.linalg.solve(noise, block) for block in blocks), np.zeros_like(prior)
    )
    covariance = np.linalg.solve(precision, np.eye(len(precision)))
    return sum(
        probability * np.trace(loss @ jacobian @ covariance @ jacobian.T)
        for jacobian, probability in zip(reference, probabilities)
    )


def test_gradient_ivr_matches_every_direct_choice_with_independent_noise_risk_and_reference():
    rng = np.random.default_rng(2701)
    candidate, labeled, reference = (rng.normal(size=(n, 2, 7)) for n in (11, 4, 6))
    basis = rng.normal(size=(7, 7))
    prior = np.eye(7) + basis @ basis.T
    noise = np.array([[0.4, 0.22], [0.22, 0.7]])
    loss = np.array([[0.8, -0.05], [-0.05, 0.2]])
    probabilities = np.arange(1, 7) / 21
    result = gradient_ivr(
        candidate, labeled, reference, 5, prior_precision=prior,
        observation_noise=noise, risk_weights=loss, reference_weights=probabilities,
    )
    current = list(labeled)
    available = list(range(len(candidate)))
    for actual in result["trace"]:
        before = _direct_risk(current, reference, prior, noise, loss, probabilities)
        after = np.array([
            _direct_risk(current + [candidate[i]], reference, prior, noise, loss, probabilities)
            for i in available
        ])
        winner = available.pop(int(after.argmin()))
        assert actual["candidate_position"] == winner
        assert actual["score"] == pytest.approx(before - after.min(), abs=1e-13)
        assert actual["risk_after"] == pytest.approx(after.min(), abs=1e-13)
        current.append(candidate[winner])
    assert result["audit"]["direct_covariance_max_error"] < 1e-12
    assert result["audit"]["parameter_covariance_min_eigenvalue"] > 0


def test_reparameterizing_outputs_leaves_risk_scores_and_selected_rows_unchanged():
    rng = np.random.default_rng(2702)
    candidate, labeled, reference = (rng.normal(size=(n, 2, 4)) for n in (13, 4, 5))
    change = np.array([[2.0, 0.3], [0, 0.25]])
    inverse = np.linalg.solve(change, np.eye(2))
    noise = np.array([[0.2, -0.05], [-0.05, 0.15]])
    loss = np.diag([0.25, 0.75])
    original = gradient_ivr(
        candidate, labeled, reference, 4, prior_precision=2.0, observation_noise=noise, risk_weights=loss
    )
    changed = gradient_ivr(
        change @ candidate, change @ labeled, change @ reference, 4, prior_precision=2.0,
        observation_noise=change @ noise @ change.T, risk_weights=inverse.T @ loss @ inverse,
    )
    assert changed["selected_candidate_positions"] == original["selected_candidate_positions"]
    np.testing.assert_allclose(changed["initial_scores"], original["initial_scores"], atol=1e-13)
    assert changed["audit"]["final_risk"] == pytest.approx(original["audit"]["final_risk"], abs=1e-13)


def test_generalized_unit_noise_matches_frozen_block_ivr():
    features = np.random.default_rng(2703).normal(size=(18, 2, 7))
    labeled, candidate = np.arange(3), np.arange(3, len(features))
    historical = unit_noise_block_ivr(features, labeled, candidate, 6)
    normalized, _ = fixed_rms_gradient_blocks(features, features)
    generalized = gradient_ivr(
        normalized[candidate], normalized[labeled], normalized, 6,
        prior_precision=1.0, observation_noise=np.eye(2), risk_weights=(1.0, 1.0),
    )
    assert generalized["selected_candidate_positions"] == historical["selected_candidate_positions"]
    np.testing.assert_allclose(generalized["initial_scores"], historical["initial_scores"], atol=1e-13)


def test_zero_duplicate_and_near_singular_blocks_and_prescribed_positions():
    features = np.ones((6, 2, 3))
    features[:, 1] += 1e-10
    noise = np.array([[1.0, 1.0 - 1e-8], [1.0 - 1e-8, 1.0]])
    result = gradient_ivr(
        features, features[:0], features, 4,
        prior_precision=1e-6, observation_noise=noise, risk_weights=np.eye(2),
    )
    assert result["selected_candidate_positions"] == [0, 1, 2, 3]
    assert result["audit"]["parameter_covariance_min_eigenvalue"] > 0
    assert result["audit"]["direct_covariance_max_error"] < 1e-9
    empty_information = posterior_ivr(
        features * 0, features, 4, observation_noise=noise, risk_weights=np.eye(2)
    )
    assert empty_information["selected_candidate_positions"] == [0, 1, 2, 3]
    assert empty_information["audit"]["final_risk"] == pytest.approx(empty_information["audit"]["initial_risk"])
    measured = posterior_ivr(
        features, features, 4, observation_noise=noise, risk_weights=np.eye(2),
        selected_candidate_positions=[5, 0, 2, 1],
    )
    assert measured["selected_candidate_positions"] == [5, 0, 2, 1]
    with pytest.raises(ValueError, match="sealed batch"):
        posterior_ivr(
            features, features, 4, observation_noise=noise, risk_weights=np.eye(2),
            selected_candidate_positions=[5, 5, 2, 1],
        )


def test_rejects_invalid_noise_risk_and_prior_separately():
    blocks = np.ones((4, 2, 2))
    with pytest.raises(np.linalg.LinAlgError):
        posterior_ivr(blocks, blocks, 1, observation_noise=np.ones((2, 2)), risk_weights=(0.5, 0.5))
    with pytest.raises(ValueError, match="positive semidefinite"):
        posterior_ivr(blocks, blocks, 1, observation_noise=np.eye(2), risk_weights=(1, -1))
    with pytest.raises(np.linalg.LinAlgError):
        gradient_ivr(blocks, blocks, blocks, 1, prior_precision=-1, observation_noise=np.eye(2), risk_weights=(1, 1))


@pytest.mark.parametrize("members", [2, 3, 5, 10])
def test_ensemble_preserves_joint_empirical_covariance_and_rank_bound(members):
    rng = np.random.default_rng(2704)
    predictions = rng.normal(size=(members, 9, 2)) + np.linspace(0, 1, 9)[None, :, None]
    factors = ensemble_factors(predictions)
    flattened = factors.reshape(18, members)
    np.testing.assert_allclose(flattened @ flattened.T, np.cov(predictions.reshape(members, -1), rowvar=False), atol=1e-13)
    np.testing.assert_allclose(
        qbc_scores(factors) ** 2, predictions.var(axis=0, ddof=1).mean(axis=1), atol=1e-13
    )
    diagnostics = factor_diagnostics(factors)
    assert diagnostics["numerical_rank"] == members - 1
    assert diagnostics["full_covariance_singular"]


def test_gaussian_epig_matches_direct_joint_entropy_in_separate_reference_population():
    rng = np.random.default_rng(2705)
    factors = ensemble_factors(rng.normal(size=(5, 12, 2)))
    noise = np.array([[0.3, 0.1], [0.1, 0.4]])
    reference_noise = np.array([[0.5, -0.1], [-0.1, 0.4]])
    probabilities = np.arange(1, 8) / 28
    result = gaussian_epig_scores(
        factors[:5], factors[5:], observation_noise=noise, reference_noise=reference_noise,
        reference_weights=probabilities, candidate_chunk=2, reference_chunk=3,
    )
    for i, candidate in enumerate(factors[:5]):
        direct = []
        for reference in factors[5:]:
            a = candidate @ candidate.T + noise
            b = reference @ reference.T + reference_noise
            cross = candidate @ reference.T
            joint = np.block([[a, cross], [cross.T, b]])
            direct.append(0.5 * (
                np.linalg.slogdet(a)[1] + np.linalg.slogdet(b)[1] - np.linalg.slogdet(joint)[1]
            ))
        assert result[i] == pytest.approx(probabilities @ direct, abs=1e-13)


def test_latent_blr_and_gradient_covariance_match_direct_parameter_solution():
    rng = np.random.default_rng(2706)
    train, prediction = rng.normal(size=(8, 3)), rng.normal(size=(5, 3))
    labels = rng.normal(size=(8, 2))
    noise = np.array([[0.5, 0.1], [0.1, 0.4]])
    direct_train = np.stack([block_diag(feature[None], feature[None]) for feature in np.c_[np.ones(8), train]])
    direct_pred = np.stack([block_diag(feature[None], feature[None]) for feature in np.c_[np.ones(5), prediction]])
    covariance = np.linalg.solve(
        2 * np.eye(8) + sum(block.T @ np.linalg.solve(noise, block) for block in direct_train), np.eye(8)
    )
    weights = covariance @ sum(
        block.T @ np.linalg.solve(noise, value) for block, value in zip(direct_train, labels)
    )
    result = latent_blr(train, labels, prediction, prior_precision=2, observation_noise=noise)
    np.testing.assert_allclose(result["mean"], direct_pred @ weights, atol=1e-13)
    np.testing.assert_allclose(
        result["predictive_marginal_covariance"], noise + direct_pred @ covariance @ direct_pred.swapaxes(-1, -2),
        atol=1e-13,
    )
    np.testing.assert_allclose(
        result["latent_factors"],
        gradient_posterior_factors(direct_pred, direct_train, prior_precision=2, observation_noise=noise)
    )


def test_mse_expected_norm_keeps_canceling_direction_scenarios():
    prediction = np.zeros((3, 2))
    jacobian = np.repeat(np.eye(2)[None], len(prediction), axis=0)
    labels = np.array([[[1, 0], [0, 3], [0, 1]], [[-1, 0], [0, -3], [1, 0]]])
    result = emcm_mse(prediction, jacobian, labels, 2)
    assert result["selected_candidate_positions"] == [1, 0]
    np.testing.assert_array_equal(result["initial_scores"], [1, 3, 1])
    np.testing.assert_allclose(result["expected_gradient_direction"], [[0, 0], [0, 0], [-0.5, -0.5]])
    assert result["audit"]["mean_pairwise_absolute_cosine"] is None


def test_quantile_coefficients_and_parameter_norm_match_autograd_including_ties():
    torch = pytest.importorskip("torch")
    from src.qgeognn_al.transfer.adaptation import quantile_target_loss

    rng = np.random.default_rng(2707)
    prediction = rng.normal(size=(4, 6))
    prediction[0, :3] = 0
    jacobian = rng.normal(size=(4, 6, 5))
    labels = rng.normal(size=(3, 4, 2))
    labels[:, 0, 0] = 0
    labels[1, 1, 1] = prediction[1, 5]
    exact = np.zeros((3, 4, 6))
    for scenario, row in np.ndindex(exact.shape[:2]):
        values = torch.tensor(prediction[row:row + 1], requires_grad=True)
        observed = torch.tensor(labels[scenario, row:row + 1])
        loss = quantile_target_loss(observed[:, 0], values[:, :3]) + quantile_target_loss(observed[:, 1], values[:, 3:])
        exact[scenario, row] = torch.autograd.grad(loss, values)[0].detach().numpy()[0]
    np.testing.assert_allclose(quantile_loss_output_gradient(prediction, labels), exact, atol=1e-13)
    gradient = np.einsum("kno,nod->knd", exact, jacobian)
    result = emcm_quantile(prediction, jacobian, labels, 3)
    np.testing.assert_allclose(result["initial_scores"], np.linalg.norm(gradient, axis=-1).mean(axis=0))
    np.testing.assert_allclose(result["expected_gradient_direction"], gradient.mean(axis=0))
