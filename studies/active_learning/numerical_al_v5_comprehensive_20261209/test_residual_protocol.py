import numpy as np
import pytest

from studies.active_learning.numerical_al_v2_20261127.posterior import gradient_ivr
from studies.active_learning.numerical_al_v4_method_improvement_20261202.residuals import noise_models
from studies.active_learning.numerical_al_v5_comprehensive_20261209.crossfit import FOLDS, split_folds
from studies.active_learning.numerical_al_v5_comprehensive_20261209.replay_learning_proxy import virtual_gain
from studies.active_learning.numerical_al_v5_comprehensive_20261209.reuse_gradient_banks import store_bank
from src.qgeognn_al.active_learning_v2.protocol import stable_hash


@pytest.mark.parametrize("scheme", ["row", "compound"])
def test_crossfit_assignments_keep_each_roles_disjoint_and_score_each_row_once(scheme):
    groups = np.repeat(np.arange(35).astype(str), np.arange(2, 37) % 7 + 2)
    folds = list(split_folds(groups, scheme, seed=887))
    assert len(folds) == FOLDS
    assert sorted(np.concatenate([fold.score for fold in folds])) == list(range(len(groups)))
    for fold in folds:
        parts = (fold.train, fold.stop, fold.calibration, fold.score)
        assert all(len(part) for part in parts)
        assert sorted(np.concatenate(parts)) == list(range(len(groups)))
        if scheme == "compound":
            assert sum(len(set(groups[part])) for part in parts) == len(set(groups))


def test_rescaling_noise_is_equivalent_to_rescaling_prior_for_batch_order_and_risk():
    rng = np.random.default_rng(910)
    l, u, reference = (rng.normal(size=(count, 2, 11)) for count in (18, 31, 21))
    noise_shape = np.array([[1.3, .24], [.24, .7]])
    scale = .21
    args = (u, l, reference, 8)
    exact = gradient_ivr(*args, observation_noise=scale * noise_shape, prior_precision=1,
                         risk_weights=(.5, .5))
    normalized = gradient_ivr(*args, observation_noise=noise_shape, prior_precision=scale,
                              risk_weights=(.5, .5))
    assert np.array_equal(exact["selected_candidate_positions"], normalized["selected_candidate_positions"])
    np.testing.assert_allclose(exact["initial_scores"], scale * normalized["initial_scores"], rtol=1e-12)
    np.testing.assert_allclose(exact["audit"]["final_risk"], scale * normalized["audit"]["final_risk"], rtol=1e-12)
    isotropic, _ = noise_models(rng.normal(size=(40, 2)))
    assert np.array_equal(isotropic["R0"], np.eye(2))
    assert isotropic["R1"][0, 0] == isotropic["R1"][1, 1]
    np.testing.assert_allclose(np.diag(isotropic["R3"]), np.diag(isotropic["R2"]) + 1e-8, atol=1e-15, rtol=0)


def test_virtual_update_includes_uncertainty_from_the_pseudo_labels():
    jacobian = np.eye(2)[None, :, :]
    residual = np.array([[1.0, 2.0]])
    bias = residual[0]
    covariance = np.diag([1.0, 4.0])
    np.testing.assert_allclose(virtual_gain(jacobian, jacobian, residual, bias, covariance), [1.25, 1.25, .625])


def test_archived_row_staging_preserves_existing_cache(tmp_path):
    identity = {"checkpoint_sha256": "same", "ordered_ids_hash": "sequence"}
    raw = np.ones((4, 2, 3), dtype=np.float32)
    evidence = {"exact_common_gpu_bank_and_l365_refit": True}
    assert store_bank(tmp_path, "archive", raw, identity, evidence) == "staged"
    assert store_bank(tmp_path, "other", -raw, identity, evidence) == "present"
    np.testing.assert_array_equal(np.load(tmp_path / f"{stable_hash(identity)}.npy"), raw)
