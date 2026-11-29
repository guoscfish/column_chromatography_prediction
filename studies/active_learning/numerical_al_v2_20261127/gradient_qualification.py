"""Fit-free posterior checks on five exact L333 CUDA checkpoints and development data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import norm

from src.qgeognn_al.active_learning_v2 import runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .audit_archived_cuda import write_csv
from .ensemble_diagnostics import _corr, _dev_checks, _gaussian_nll, _joint_nll
from .gradients import extract_bank
from .posterior import factor_diagnostics, fixed_rms_gradient_blocks, gradient_posterior_factors
from .states import CONFIG, PREREG, STUDY, check_inputs, load_model, snapshot

FROZEN = STUDY / "GRADIENT_QUALIFICATION_CONFIG.json"
FROZEN_SHA256 = "411b8f54b29558ceb6244e7bf9bbb74c3f9703a552010451000aea4a50726228"


def load_gradient_capture(root, seed, contract, labeled, pool, validation):
    directory = root / f"seed_{seed}_round_00"
    receipt = json.loads((directory / "receipt.json").read_text())
    data = directory / "arrays.npz"
    if (receipt["source_checkpoint_sha256"] != contract["checkpoint_sha256"]
            or receipt["source_checkpoint_state_hash"] != contract["checkpoint_state_hash"]
            or receipt["arrays_sha256"] != sha256_file(data)
            or receipt["source_receipt_hash"] != stable_hash(contract)
            or receipt["test_truth_access_count"] != 0):
        raise RuntimeError("existing gradient bank differs from the same common checkpoint")
    with np.load(data, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in (
            "labeled", "pool", "validation", "validation_truth", "predictions", "gradient_sketch",
        )}
    if any(not np.array_equal(arrays[key], expected) for key, expected in (
        ("labeled", labeled), ("pool", pool), ("validation", validation),
    )):
        raise RuntimeError("existing gradient bank or predictions are out of canonical order")
    if arrays["gradient_sketch"].shape != (len(labeled) + len(pool), 2, 512):
        raise RuntimeError("unexpected full-network two-endpoint sketch shape")
    return receipt, arrays


def marginal_metrics(seed, rule, setup, residual, prediction, factor):
    noise = np.asarray(rule["noise"], dtype=float)
    latent = factor @ factor.swapaxes(-1, -2)
    total = latent + noise
    endpoint_rows = []
    for endpoint in range(2):
        variance = total[:, endpoint, endpoint]
        error = residual[:, endpoint]
        row = {
            "seed": seed, "endpoint": f"V{endpoint + 1}", "n": len(error),
            "prior_precision": rule["prior_precision"], "noise_variance": noise[endpoint, endpoint],
            "noise_cross_covariance": noise[0, 1], "rmse": float(np.sqrt(np.mean(error**2))),
            "nll": float(_gaussian_nll(error**2, variance).mean()),
            "mean_latent_variance": float(latent[:, endpoint, endpoint].mean()),
            "mean_predictive_variance": float(variance.mean()),
            "spearman_latent_variance_vs_abs_error": _corr(latent[:, endpoint, endpoint], np.abs(error)),
            "spearman_prediction_size_vs_abs_error": _corr(np.abs(prediction[:, endpoint]), np.abs(error)),
        }
        for level in setup["marginal_endpoints"]:
            threshold = norm.ppf((1 + level) / 2)
            row[f"coverage{round(100 * level)}"] = float(np.mean(np.abs(error) <= threshold * np.sqrt(variance)))
        endpoint_rows.append(row)
    details = factor_diagnostics(factor)
    eigenvalues = np.linalg.eigvalsh(total)
    joint = {
        "seed": seed,
        "joint_nll": float(_joint_nll(residual, total).mean()),
        "latent_cross_output_covariance_mean": float(latent[:, 0, 1].mean()),
        "predictive_cross_output_covariance_mean": float(total[:, 0, 1].mean()),
        "global_residual_sample_cross_output_covariance": float(np.cov(residual.T)[0, 1]),
        "min_2x2_predictive_eigenvalue": float(eigenvalues.min()),
        "max_2x2_predictive_condition_number": float(np.max(eigenvalues[:, 1] / eigenvalues[:, 0])),
        "empirical_validation_factor_rank": details["numerical_rank"],
        "validation_factor_covariance_entropy_effective_rank": details["effective_rank"],
        "validation_factor_covariance_positive_subspace_condition_number": details["positive_subspace_condition_number"],
    }
    return endpoint_rows, joint


def run_seed(args, seed, setup):
    started = time.perf_counter()
    context = seq.SequentialSeedContext(seed, seq._partition(seed), args.capture_root / f"context_{seed}", PREREG)
    labeled, pool, checkpoint, archive_contract = snapshot(context, args.anchor_root, 0)
    validation = context.roles["validation"]
    archive_receipt, arrays = load_gradient_capture(args.capture_root, seed, archive_contract, labeled, pool, validation)
    if not np.array_equal(arrays["validation_truth"], context.validation_truth):
        raise RuntimeError("validation truth differs from authorized split-restricted label load")
    model = load_model(checkpoint, archive_contract["checkpoint_state_hash"])
    cfg = CONFIG["acquisition"]["gradient"]
    mapped = (cfg["sketch_dimension"], seed + cfg["projection_seed_offset"])
    val_grad = extract_bank(
        model, zip(*runner.loader_pair(context.atom, context.angle, validation, batch_size=1), strict=True),
        validation, maps=[mapped],
    )[mapped]
    scale = np.array([archive_receipt["endpoint_scales"][name] for name in ("V1", "V2")], dtype=float)
    outer_grad = arrays["gradient_sketch"].astype(float) / scale[None, :, None]
    validation_normalized, reference_energy = fixed_rms_gradient_blocks(
        val_grad / scale[None, :, None], outer_grad[len(labeled):],
    )
    labeled_normalized = outer_grad[:len(labeled)] / np.sqrt(reference_energy)
    prediction = arrays["predictions"][0, len(pool):][:, [1, 4]].astype(float) / scale
    truth = arrays["validation_truth"].astype(float) / scale
    groups = context.partition.iloc[validation]["canonical_smiles"].astype(str).to_numpy()
    if len(prediction) != len(validation) or len(set(groups)) < 5:
        raise RuntimeError("incomplete held-out development reference")
    endpoint_rows, joint_rows, baseline, joint_baselines = [], [], [], []
    for name, rule in setup["scenarios"].items():
        if rule["normalization"] == "none":
            val_design, labeled_design = val_grad / scale[None, :, None], outer_grad[:len(labeled)]
        else:
            val_design, labeled_design = validation_normalized, labeled_normalized
        factor = gradient_posterior_factors(
            val_design, labeled_design, prior_precision=rule["prior_precision"], observation_noise=rule["noise"],
        )
        endpoints, joint = marginal_metrics(seed, rule, setup, truth - prediction, prediction, factor)
        endpoint_rows.extend({"scenario": name, **row} for row in endpoints)
        joint_rows.append({"scenario": name, **joint})
        if name in {"stage_a_raw_no_rms", "rms_unit"}:
            compare, full_joint = _dev_checks(seed, "full_network_gradient_" + name, prediction, factor, truth, groups)
            baseline.extend({"scenario": name, **row} for row in compare)
            joint_baselines.append({"scenario": name, **full_joint})
    record = {
        "seed": seed, "source_round": 0, "labeled_rows": len(labeled), "validation_rows": len(validation),
        "capture_array_sha256": archive_receipt["arrays_sha256"], "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_state_hash": archive_contract["checkpoint_state_hash"],
        "round_contract_hash": stable_hash(archive_contract), "L_ids_hash": archive_receipt["L_t_ids_hash"],
        "U_ids_hash": archive_receipt["U_t_ids_hash"], "validation_ids_hash": ids_hash(context.ids(validation)),
        "ordered_validation_ids_hash": stable_hash(context.ids(validation)), "sketch_dimension": mapped[0],
        "sketch_seed": mapped[1], "train_reference_energy": reference_energy,
        "elapsed_cpu_wall_seconds": time.perf_counter() - started,
    }
    print(f"Gradient posterior development-state check complete for seed {seed}", flush=True)
    return endpoint_rows, joint_rows, baseline, joint_baselines, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-root", type=Path, required=True)
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=STUDY / "frozen_results")
    args = parser.parse_args()
    if sha256_file(FROZEN) != FROZEN_SHA256:
        raise RuntimeError("gradient qualification scenarios differ from the frozen configuration")
    setup = json.loads(FROZEN.read_text())
    check_inputs()
    endpoints, joints, baseline, joint_baseline, records = [], [], [], [], []
    for seed in CONFIG["stage_a"]["seeds"]:
        endpoint_rows, joint_rows, compare, joint, record = run_seed(args, seed, setup)
        endpoints.extend(endpoint_rows)
        joints.extend(joint_rows)
        baseline.extend(compare)
        joint_baseline.extend(joint)
        records.append(record)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in {
        "gradient_qualification_marginal.csv": endpoints,
        "gradient_qualification_joint.csv": joints,
        "gradient_qualification_development_folds.csv": baseline,
        "gradient_qualification_development_joint.csv": joint_baseline,
    }.items():
        write_csv(args.output / filename, rows)
    atomic_json(args.output / "gradient_qualification_receipt.json", {
        "qualification": "EXPLORATORY_VALIDATION_REUSED",
        "config_sha256": sha256_file(FROZEN), "code_sha256": sha256_file(Path(__file__)),
        "parent_configs_sha256": {name: sha256_file(STUDY / name) for name in
                                  ("FROZEN_CONFIG.json", "ENSEMBLE_DIAGNOSTIC_CONFIG.json")},
        "source_code_sha256": {name: sha256_file(STUDY / name) for name in (
            "states.py", "gradients.py", "posterior.py", "ensemble_diagnostics.py",
        )},
        "states": records, "test_truth_access_count": 0, "newly_revealed_candidate_labels": 0,
        "new_main_fits": 0, "validation_jacobian_rows": sum(row["validation_rows"] for row in records),
        "development_fold_cost": {
            "two_covariate_control_variance_optimization_calls": 200,
            "homoscedastic_control_closed_form_estimates": 100,
            "constant_bias_control_closed_form_estimates": 50,
            "joint_cross_row_conditioning_updates": 50,
        },
    })


if __name__ == "__main__":
    main()
