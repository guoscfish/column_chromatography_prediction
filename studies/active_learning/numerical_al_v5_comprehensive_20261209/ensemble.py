"""Nested, state-bound QGeoGNN committees and unchanged V2 acquisition objectives."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.benchmark_protocol import initialization_seed
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file

from ..numerical_al_v2_20261127 import run_cuda as cuda
from ..numerical_al_v2_20261127.numerical_selectors import hybrid_top25_v2
from ..numerical_al_v2_20261127.posterior import ensemble_factors, factor_diagnostics, posterior_ivr
from ..numerical_al_v2_20261127.run_a100_ensemble_diagnostics import atomic_array
from ..numerical_al_v2_20261127.states import load_model
from ..numerical_al_v3_long_horizon_20261129.run_v3 import seal_attempt

COMMITTEE_SIZES = (3, 5, 10)
SELECTORS = ("hybrid", "ensemble_ivr")
_CONFIG = cuda.CONFIG["acquisition"]


def select_committee(method, prediction, scales, *, latent=None, labeled_count=None, batch_size=32):
    """Consume ordered K×U×6 physical-unit member predictions."""
    output = np.asarray(prediction)
    scale = np.asarray(scales, dtype=float)
    if (
        output.ndim != 3 or output.shape[0] not in COMMITTEE_SIZES or output.shape[2] != 6
        or not 0 < batch_size <= output.shape[1] or not np.isfinite(output).all()
        or scale.shape != (2,) or not np.isfinite(scale).all() or np.any(scale <= 0)
    ):
        raise ValueError("Expected a finite nested K3/K5/K10 prediction bank and positive endpoint scales")
    factors = ensemble_factors(output[..., [1, 4]] / scale)
    if method == "hybrid":
        if latent is None or labeled_count is None:
            raise ValueError("Hybrid requires ordered member-0 L/U latent")
        features = np.asarray(latent)
        if features.shape != (labeled_count + output.shape[1], 128) or not np.isfinite(features).all():
            raise ValueError("Member-0 latent does not match committee rows")
        chosen = hybrid_top25_v2(features, output, labeled_count, scale, batch_size)
        results = {
            "selected_candidate_positions": chosen["selected_pool_positions"],
            "initial_scores": chosen["uncertainty_scores"],
            "trace": None,
            "audit": {"shortlist_count": len(chosen["shortlist_pool_positions"]),
                      "reference_rows": output.shape[1], "candidate_rows": output.shape[1]},
        }
    elif method == "ensemble_ivr":
        results = posterior_ivr(
            factors, factors, batch_size,
            observation_noise=_CONFIG["observation_noise_standardized"],
            risk_weights=_CONFIG["endpoint_weights_on_standardized_q50"],
        )
    else:
        raise ValueError(f"Unsupported committee selector {method}")
    results["audit"].update(member_count=len(output), formal_evaluation_member=0,
                            factor_diagnostics=factor_diagnostics(factors))
    return results


def committee_identity(context, round_index, labeled, pool, checkpoint, main_fit, device_binding):
    """State identity excludes K and selector so qualified identical states share prefixes."""
    if sha256_file(checkpoint) != main_fit["checkpoint_sha256"]:
        raise ValueError("Member 0 checkpoint changed before committee construction")
    partition = np.asarray(context.roles["validation"])
    test = np.asarray(context.roles["test"])
    rows = np.r_[labeled, pool, partition]
    if len(np.unique(rows)) != len(rows) or np.intersect1d(rows, test).size:
        raise ValueError("Committee requires disjoint L/U/development X with the test role sealed")
    if not isinstance(device_binding, dict) or not device_binding.get("gpu_uuid") or not device_binding.get("hardware_parity_sha256"):
        raise ValueError("Committee cache requires the actual physical device and qualified software binding")
    return {
        "outer_seed": context.seed, "source_round": round_index,
        "ordered_L_sha256": stable_hash(context.ids(labeled)),
        "ordered_U_sha256": stable_hash(context.ids(pool)),
        "ordered_validation_sha256": stable_hash(context.ids(partition)),
        "checkpoint_sha256": main_fit["checkpoint_sha256"],
        "checkpoint_state_hash": main_fit["checkpoint_state_hash"],
        "context_sha256": stable_hash(context.context_contract),
        "member_training_sha256": [stable_hash(context.training_config(m)) for m in range(10)],
        "implementation_sha256": sha256_file(Path(__file__)),
        "qualified_device": device_binding,
    }


def _fit_metadata(context, labeled, pool, member, directory):
    checkpoint = directory / "best.pt"
    audit_path = directory / "fit_audit.json"
    fit = seq._json(audit_path)
    if (
        fit["train_ids_hash"] != ids_hash(context.ids(labeled))
        or fit["validation_ids_hash"] != ids_hash(context.ids(context.roles["validation"]))
        or fit["initialization_seed"] != initialization_seed(context.seed, member)
        or fit["checkpoint_sha256"] != sha256_file(checkpoint)
        or fit["prediction_sha256"] != sha256_file(directory / "predictions.csv.gz")
        or fit["prediction_rows"] != len(pool)
        or fit["train_rows"] != len(labeled)
        or fit["test_labels_used_for_fit_or_checkpoint_selection"] != 0
        or fit["test_graph_label_state"] != "zero_sentinel"
        or fit["model_variant"] != "qgeognn_v2"
    ):
        raise ValueError("Auxiliary fit is incompatible with committee state")
    return checkpoint, fit


def _member(context, identity, labeled, truth, predict_rows, member, directory, main_checkpoint, main_fit):
    record_path, prediction_path = directory / "receipt.json", directory / "prediction.npy"
    fit_dir = directory / "fit"
    pool = predict_rows[:-len(context.roles["validation"])]
    expected = {
        "state_sha256": stable_hash(identity), "member": member, "test_truth_access_count": 0,
        "ordered_prediction_ids_sha256": stable_hash(context.ids(predict_rows)),
    }
    if record_path.is_file():
        record = seq._json(record_path)
        if member == 0:
            checkpoint, fit = main_checkpoint, main_fit
        else:
            checkpoint, fit = _fit_metadata(context, labeled, pool, member, fit_dir)
        if (any(record[key] != value for key, value in expected.items())
                or record["prediction_sha256"] != sha256_file(prediction_path)
                or record["checkpoint_sha256"] != sha256_file(checkpoint)
                or record["checkpoint_state_hash"] != fit["checkpoint_state_hash"]):
            raise ValueError("Saved committee member or prediction changed")
        return np.load(prediction_path, allow_pickle=False), {**record, "reused": True}
    directory.mkdir(parents=True, exist_ok=True)
    if member == 0:
        checkpoint, fit = main_checkpoint, main_fit
    else:
        state = cuda.fit_recovery_status(fit_dir)
        if state == "partial":
            seal_attempt(fit_dir, directory / "attempts", "interrupted_V5_auxiliary_fit")
        # The frozen fitting entry revalidates a completed interrupted fit without changing it.
        context.fit(method="v5_nested_committee", round_index=identity["source_round"], member=member,
                    labeled_indices=labeled, labeled_truth=truth, prediction_indices=pool, runtime=fit_dir)
        checkpoint, fit = _fit_metadata(context, labeled, pool, member, fit_dir)
    started = perf_counter()
    model = load_model(checkpoint, fit["checkpoint_state_hash"])
    prediction = np.vstack((cuda.predict(model, context, pool),
                            cuda.predict(model, context, context.roles["validation"])))
    if prediction.shape != (len(predict_rows), 6) or not np.isfinite(prediction).all():
        raise ValueError("Committees must produce six finite outputs on ordered U/development rows")
    inference_seconds = perf_counter() - started
    atomic_array(prediction_path, prediction)
    receipt = {
        **expected, "checkpoint_sha256": fit["checkpoint_sha256"],
        "checkpoint_state_hash": fit["checkpoint_state_hash"], "prediction_sha256": sha256_file(prediction_path),
        "train_ids_hash": ids_hash(context.ids(labeled)),
        "validation_ids_hash": ids_hash(context.ids(context.roles["validation"])),
        "initialization_seed": initialization_seed(context.seed, member),
        "training_seconds": float(fit["training_seconds"]) if member else 0.0,
        "inference_seconds": inference_seconds,
    }
    seq._write_json_once(record_path, receipt)
    return prediction, {**receipt, "reused": member == 0}


def capture_committee(context, *, round_index, labeled, pool, truth, main_checkpoint, main_fit,
                      member_count, cache_root, device_binding):
    """Train only missing prefix members, under the caller's physical GPU lease."""
    if member_count not in COMMITTEE_SIZES:
        raise ValueError("Committee size must be one of the frozen prefixes")
    main_checkpoint = Path(main_checkpoint)
    bound = committee_identity(context, round_index, labeled, pool, main_checkpoint, main_fit, device_binding)
    root = Path(cache_root) / stable_hash(bound)
    root.mkdir(parents=True, exist_ok=True)
    seq._write_json_once(root / "state.json", bound)
    predict_rows = np.r_[pool, context.roles["validation"]]
    values, receipts = [], []
    for member in range(member_count):
        directory = root / f"member_{member:02d}"
        array, receipt = _member(context, bound, labeled, truth, predict_rows, member, directory, main_checkpoint, main_fit)
        if array.shape != (len(predict_rows), 6) or not np.isfinite(array).all():
            raise ValueError("Stored member prediction shape is unsupported")
        values.append(array)
        receipts.append({**receipt, "member_receipt_sha256": sha256_file(directory / "receipt.json")})
    predictions = np.stack(values)
    return {"pool_predictions": predictions[:, :len(pool)], "validation_predictions": predictions[:, len(pool):],
            "member_receipts": receipts, "state": bound, "state_sha256": stable_hash(bound)}
