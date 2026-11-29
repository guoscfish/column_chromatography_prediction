"""Expected per-row parameter-gradient norms from joint pseudo-label scenarios."""
from __future__ import annotations

import numpy as np

from .posterior import _validate_batch_size


def _inputs(point_prediction, jacobian, pseudo_labels, outputs):
    prediction = np.asarray(point_prediction, dtype=np.float64)
    jacobian = np.asarray(jacobian, dtype=np.float64)
    pseudo_labels = np.asarray(pseudo_labels, dtype=np.float64)
    if prediction.ndim != 2 or prediction.shape[1] != outputs or not len(prediction):
        raise ValueError(f"prediction must be nonempty and shaped rows x {outputs}")
    if jacobian.ndim != 3 or jacobian.shape[:2] != prediction.shape or not jacobian.shape[-1]:
        raise ValueError(f"jacobian must be shaped rows x {outputs} x features")
    if pseudo_labels.ndim != 3 or pseudo_labels.shape[1:] != (len(prediction), 2) or not len(pseudo_labels):
        raise ValueError("pseudo_labels must be nonempty and shaped scenarios x rows x 2")
    if not all(np.isfinite(array).all() for array in (prediction, jacobian, pseudo_labels)):
        raise ValueError("EMCM needs finite inputs")
    return prediction, jacobian, pseudo_labels


def _weights(values):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (2,) or not np.isfinite(values).all() or np.any(values < 0) or values.max() == 0:
        raise ValueError("endpoint weights must be finite, nonnegative, and nonzero")
    return values


def _result(coefficients, jacobian, batch_size):
    _validate_batch_size(batch_size, len(jacobian))
    # The output Gram computes each scenario's parameter-gradient norm without
    # materializing a scenarios x rows x parameter-dimension tensor.
    gram = jacobian @ jacobian.swapaxes(-1, -2)
    norm_squared = np.einsum("kno,nop,knp->kn", coefficients, gram, coefficients, optimize=True)
    sample_norms = np.sqrt(np.maximum(norm_squared, 0))
    scores = sample_norms.mean(axis=0)
    expected_direction = np.einsum("no,nod->nd", coefficients.mean(axis=0), jacobian, optimize=True)
    if not all(np.isfinite(array).all() for array in (scores, expected_direction)):
        raise FloatingPointError("EMCM produced nonfinite gradient summaries")
    selected = np.argsort(-scores, kind="stable")[:batch_size]
    direction = expected_direction[selected]
    norm = np.linalg.norm(direction, axis=1)
    direction = direction[norm > 0] / norm[norm > 0, None]
    cosine = direction @ direction.T
    pairwise = cosine[np.triu_indices(len(direction), 1)]
    return {
        "selected_candidate_positions": selected.tolist(),
        "initial_scores": scores,
        "expected_gradient_direction": expected_direction,
        "expected_gradient_direction_norm": np.linalg.norm(expected_direction, axis=1),
        "trace": [
            {"candidate_position": int(position), "score": float(scores[position])}
            for position in selected
        ],
        "audit": {
            "candidate_rows": len(jacobian),
            "pseudo_label_scenarios": len(coefficients),
            "direction_nonzero_rows_in_batch": len(direction),
            "mean_pairwise_signed_cosine": float(pairwise.mean()) if len(pairwise) else None,
            "mean_pairwise_absolute_cosine": float(np.abs(pairwise).mean()) if len(pairwise) else None,
        },
    }


def emcm_mse(candidate_q50, candidate_jacobian, pseudo_labels, batch_size=32, *, risk_weights=(0.5, 0.5)):
    """EMCM adapted to two normalized q50 outputs and equal-cost experiment rows."""
    prediction, jacobian, labels = _inputs(candidate_q50, candidate_jacobian, pseudo_labels, 2)
    coefficients = 2 * (prediction[None] - labels) * _weights(risk_weights)
    return _result(coefficients, jacobian, batch_size)


def quantile_loss_output_gradient(prediction, pseudo_labels, *, endpoint_weights=(1.0, 1.0)):
    """Frozen-BN derivative of the actual equal-weight six-output training loss.

    Prediction and candidate pseudo-labels use the raw training target units.
    The six columns are endpoint-major q10, q50, q90. The pinball tie
    subgradient matches torch.maximum; zero-gap penalties match torch.relu.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    labels = np.asarray(pseudo_labels, dtype=np.float64)
    if (
        prediction.ndim != 2 or prediction.shape[1] != 6 or labels.ndim != 3
        or labels.shape[1:] != (len(prediction), 2)
        or not np.isfinite(prediction).all() or not np.isfinite(labels).all()
    ):
        raise ValueError("expected finite rows x 6 predictions and scenarios x rows x 2 pseudo-labels")
    prediction = prediction.reshape(1, len(prediction), 2, 3)
    residual = labels[..., None] - prediction
    levels = np.array([0.1, 0.5, 0.9])
    coefficient = np.where(residual > 0, -levels, np.where(residual < 0, 1 - levels, 0.5 - levels))
    coefficient[..., 1] = -2 * residual[..., 1]
    low_cross = prediction[..., 0] > prediction[..., 1]
    high_cross = prediction[..., 1] > prediction[..., 2]
    coefficient[..., 0] += low_cross
    coefficient[..., 1] += high_cross.astype(np.float64) - low_cross
    coefficient[..., 2] -= high_cross
    coefficient *= _weights(endpoint_weights)[None, None, :, None]
    return coefficient.reshape(len(labels), prediction.shape[1], 6)


def emcm_quantile(
    candidate_training_outputs, candidate_jacobian, pseudo_labels, batch_size=32, *,
    endpoint_weights=(1.0, 1.0),
):
    """EMCM for the QGeoGNN six-output loss with frozen normalization state."""
    prediction, jacobian, labels = _inputs(candidate_training_outputs, candidate_jacobian, pseudo_labels, 6)
    coefficients = quantile_loss_output_gradient(prediction, labels, endpoint_weights=endpoint_weights)
    return _result(coefficients, jacobian, batch_size)
