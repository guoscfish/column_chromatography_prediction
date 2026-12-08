"""Training-loss-sensitive design using only known L labels and pre-query forecasts."""

from __future__ import annotations

import numpy as np

from studies.active_learning.numerical_al_v2_20261127.posterior import gradient_ivr


def training_loss_derivative(truth, prediction):
    """Return the actual per-row raw-mL loss derivative for all six outputs."""
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if prediction.shape != (len(truth), 6) or truth.shape != (len(truth), 2):
        raise ValueError("Expected row-aligned targets and six quantile forecasts")
    if not np.isfinite(prediction).all() or not np.isfinite(truth).all():
        raise ValueError("Loss proxy inputs must be finite")
    q = prediction.reshape(-1, 2, 3)
    delta = q - truth[:, :, None]
    pinball = (np.sign(delta) + 1) / 2 - np.array([0.1, 0.5, 0.9])
    pinball[:, :, 1] = 2 * delta[:, :, 1]
    crossing_low = np.asarray(q[:, :, 0] > q[:, :, 1], dtype=float)
    crossing_high = np.asarray(q[:, :, 1] > q[:, :, 2], dtype=float)
    pinball += np.stack((crossing_low, crossing_high - crossing_low, -crossing_high), axis=-1)
    return pinball.reshape(-1, 6)


def select_training_aware(
    l_jacobian, u_jacobian, l_predictions, u_predictions, l_truth, endpoint_scales, *,
    batch_size=32, selected_candidate_positions=None,
):
    """Prototype data-space IVR with label-sensitive loss-gradient design blocks.

    U forecasts define a synthetic low/high response. They are neither observed
    candidate labels nor claimed calibrated draws. Input Jacobians are raw-mL
    derivatives of the six training outputs, sketched on shared coordinates.
    """
    labeled, pool = (np.asarray(value, dtype=float) for value in (l_jacobian, u_jacobian))
    if (labeled.ndim != 3 or labeled.shape[1] != 6 or not len(labeled) or pool.ndim != 3
            or pool.shape[1:] != labeled.shape[1:] or not np.isfinite(labeled).all() or not np.isfinite(pool).all()):
        raise ValueError("Expected nonempty L and finite L/U six-output Jacobians on shared coordinates")
    scales = np.asarray(endpoint_scales, dtype=float)
    if scales.shape != (2,) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Expected the two positive frozen L333 endpoint scales")
    jac = np.concatenate((labeled, pool), axis=0)
    pred = np.concatenate((l_predictions, u_predictions), axis=0).reshape(-1, 2, 3)
    low, high = pred.min(axis=2), pred.max(axis=2)
    c = (training_loss_derivative(high, pred.reshape(-1, 6))
         - training_loss_derivative(low, pred.reshape(-1, 6))) / 2
    block = np.einsum("nej,nejd->ned", c.reshape(-1, 2, 3), jac.reshape(len(jac), 2, 3, -1))
    known = training_loss_derivative(l_truth, l_predictions)
    l_gradient = np.einsum("nq,nqd->nd", known, labeled)
    second_moment = np.mean(l_gradient ** 2, axis=0)
    positive = second_moment[second_moment > 0]
    if not len(positive):
        raise ValueError("The known labeled support has no nonzero training gradient")
    median = np.median(positive)
    inverse_rms = np.clip(np.sqrt(median / (second_moment + 0.1 * median)), 0.25, 4.0)
    root = np.sqrt(inverse_rms)
    design = block * root
    rms = np.sqrt(np.mean(np.sum(design[:len(labeled)] ** 2, axis=-1)))
    if not np.isfinite(rms) or rms <= 0:
        raise ValueError("No label-sensitive signal on the known support")
    design /= rms
    reference = pool[:, (1, 4)] * root / scales[None, :, None]
    result = gradient_ivr(
        design[len(labeled):], design[:len(labeled)], reference, batch_size,
        prior_precision=1.0, observation_noise=np.eye(2), risk_weights=(0.5, 0.5),
        selected_candidate_positions=selected_candidate_positions,
    )
    result["audit"].update({
        "method": "ta_loss_contrast_ivr_r0",
        "weight_ceiling": 4.0, "weight_floor": 0.25, "labeled_design_rms": float(rms),
        "u_label_access_count": 0, "test_label_access_count": 0,
    })
    return result
