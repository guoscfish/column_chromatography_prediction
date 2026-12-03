import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from studies.active_learning.numerical_al_v4_method_improvement_20261202.residuals import (
    VARIANCE_FLOOR,
    condition_on_residuals,
    group_folds,
    grouped_ridge_oof,
    noise_models,
    probability_metrics,
)


def test_noise_models_follow_sample_covariance_and_row_shrinkage():
    left = np.linspace(-1.0, 1.0, 20)
    residuals = np.c_[2 + left, -0.5 + 0.8 * left + 0.05 * np.sin(10 * left)]
    models, audit = noise_models(residuals)
    covariance = np.cov(residuals, rowvar=False)
    products = (residuals[:, 0] - 2) * (residuals[:, 1] + 0.5) * len(left) / (len(left) - 1)
    alpha = np.var(products, ddof=1) / (len(left) * covariance[0, 1] ** 2)
    assert 0 < alpha < 1
    assert audit["shrinkage_alpha"] == pytest.approx(alpha)
    assert audit["mean_residual"] == pytest.approx([2.0, -0.5])
    np.testing.assert_array_equal(models["R0"], np.eye(2))
    np.testing.assert_allclose(models["R1"], np.eye(2) * np.trace(covariance) / 2)
    np.testing.assert_allclose(models["R2"], np.diag(np.diag(covariance)))
    expected = (1 - alpha) * covariance + alpha * np.diag(np.diag(covariance)) + VARIANCE_FLOOR * np.eye(2)
    np.testing.assert_allclose(models["R3"], expected)


def test_cluster_shrinkage_uses_cluster_variance_and_singular_residuals_remain_spd():
    residuals = np.c_[np.arange(6), -np.arange(6)]
    groups = ["a", "a", "b", "c", "c", "d"]
    models, audit = noise_models(residuals, molecule_groups=groups)
    centered = residuals - residuals.mean(axis=0)
    products = centered[:, 0] * centered[:, 1] * 6 / 5
    sums = [(products[np.asarray(groups) == group] - products.mean()).sum() for group in ("a", "b", "c", "d")]
    variance = 4 * sum(value**2 for value in sums) / (3 * 36)
    assert audit["shrinkage_offdiagonal_sampling_variance"] == pytest.approx(variance)
    assert audit["shrinkage_sampling_units"] == 4
    assert models["R3"][0, 1] < 0
    assert min(audit["eigenvalues"]["R3"]) > 0
    zero_variance, _ = noise_models(np.ones((5, 2)))
    for key in ("R1", "R2", "R3"):
        np.testing.assert_array_equal(zero_variance[key], VARIANCE_FLOOR * np.eye(2))
    with pytest.raises(ValueError, match="distinct molecules"):
        noise_models(residuals, molecule_groups=["a"] * 6)


@pytest.mark.parametrize("dimensions", (3, 30))
def test_group_oof_does_not_fit_its_held_out_targets(dimensions):
    rng = np.random.default_rng(123)
    x = rng.normal(size=(21, dimensions))
    y = rng.normal(size=(21, 2))
    molecules = np.repeat(list("ABCDEFG"), 3)
    result = grouped_ridge_oof(x, y, molecules, folds=5, seed=43)
    folds = result["fold_ids"]
    assert set(folds.tolist()) == set(range(5))
    assert all(len(set(folds[molecules == group])) == 1 for group in set(molecules))
    assert result["audit"]["fits"] == 5
    permuted = rng.permutation(len(x))
    np.testing.assert_array_equal(group_folds(molecules[permuted], folds=5, seed=43), folds[permuted])
    held_out = folds == 0
    altered = y.copy()
    altered[held_out] += 1000
    second = grouped_ridge_oof(x, altered, molecules, folds=5, seed=43)
    np.testing.assert_array_equal(result["normalized_predictions"][held_out], second["normalized_predictions"][held_out])
    assert not np.allclose(result["normalized_predictions"][~held_out], second["normalized_predictions"][~held_out])
    np.testing.assert_allclose(result["normalized_residuals"], y - result["normalized_predictions"])


def test_cross_row_conditioning_agrees_with_direct_joint_gaussian():
    rng = np.random.default_rng(121)
    calibration = rng.normal(size=(4, 2, 3))
    evaluation = rng.normal(size=(5, 2, 3))
    errors = rng.normal(size=(4, 2))
    noise = np.array([[0.5, 0.05], [0.05, 0.2]])
    shift, covariance = condition_on_residuals(calibration, errors, evaluation, noise)
    design = calibration.reshape(-1, 3)
    joint = design @ design.T + np.kron(np.eye(len(calibration)), noise)
    cross = evaluation @ design.T
    np.testing.assert_allclose(shift, (cross @ np.linalg.solve(joint, errors.ravel())))
    for i, eval_factor in enumerate(evaluation):
        expected = noise + eval_factor @ eval_factor.T - cross[i] @ np.linalg.solve(joint, cross[i].T)
        np.testing.assert_allclose(covariance[i], expected, rtol=1e-12)


def test_probability_metrics_report_normalized_width_and_joint_density():
    errors = np.array([[0.0, 3.0], [-0.1, -0.2], [2.0, 0.1]])
    covariance = np.array([[1.0, 0.25], [0.25, 2.0]])
    metrics = probability_metrics(errors, np.broadcast_to(covariance, (len(errors), 2, 2)))
    assert metrics["joint_mean_nll"] == pytest.approx(-multivariate_normal.logpdf(errors, cov=covariance).mean())
    assert metrics["endpoint_coverage"] == pytest.approx([2 / 3, 2 / 3])
    assert metrics["endpoint_mean_interval_width"] == pytest.approx(2 * norm.ppf(0.9) * np.sqrt([1.0, 2.0]))
    assert metrics["endpoint_spearman_squared_residual_variance"] == [None, None]
