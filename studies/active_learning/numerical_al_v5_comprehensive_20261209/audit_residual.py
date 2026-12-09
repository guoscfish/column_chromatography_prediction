"""Replay matched residual noise scale/shape controls without reading candidate labels."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash
from src.qgeognn_al.artifacts import sha256_file
from ..numerical_al_v2_20261127.posterior import gradient_ivr


def replay(bank, n_labels, models):
    pool = bank[n_labels:]
    args = (pool, bank[:n_labels], pool, 32)
    r1, r2, r3 = (np.asarray(models[name]) for name in ("R1", "R2", "R3"))
    factor = float(r1[0, 0])
    controls = {
        "R0": (np.eye(2), 1.0),
        "R1": (r1, 1.0),
        "R1_prior_equivalent": (np.eye(2), factor),
        "R2": (r2, 1.0),
        "R3": (r3, 1.0),
        "R2_trace_2": (2 * r2 / np.trace(r2), 1.0),
        "R3_trace_2": (2 * r3 / np.trace(r3), 1.0),
        "R3_diagonal_control": (np.diag(np.diag(r3)), 1.0),
    }
    results = {name: gradient_ivr(*args, observation_noise=noise, prior_precision=prior, risk_weights=(.5, .5))
               for name, (noise, prior) in controls.items()}
    r1_positions = results["R1"]["selected_candidate_positions"]
    equivalent = results["R1_prior_equivalent"]
    errors = np.abs(results["R1"]["initial_scores"] - factor * equivalent["initial_scores"])
    if not np.array_equal(r1_positions, equivalent["selected_candidate_positions"]) or not np.allclose(
        results["R1"]["initial_scores"], factor * equivalent["initial_scores"], rtol=1e-10, atol=1e-12
    ):
        raise RuntimeError("production prior/noise rescaling failed exact ordering or relative score check")
    first = set(results["R0"]["selected_candidate_positions"])
    diagonal = set(results["R3_diagonal_control"]["selected_candidate_positions"])
    return [{
        "model": name, "precision_multiplier": controls[name][1], "noise_trace": float(np.trace(controls[name][0])),
        "batch_overlap_r0": len(first & set(result["selected_candidate_positions"])),
        "batch_overlap_r3_same_diagonal": len(diagonal & set(result["selected_candidate_positions"])),
        "raw_initial_risk": result["audit"]["initial_risk"], "raw_final_risk": result["audit"]["final_risk"],
        "scalar_equivalence_singleton_max_abs_error": float(errors.max()),
        "potentially_distinct_batch": not np.array_equal(result["selected_candidate_positions"], results["R0"]["selected_candidate_positions"]),
    } for name, result in results.items()]


def audit_case(round_dir, calibration):
    fit = seq._json(round_dir / "fit_receipt.json")
    selection = seq._json(round_dir / "selection_receipt.json")
    covariance = seq._json(calibration / "crossfit_receipt.json")
    bank_name = "acquisition_artifacts/gradient_bank.npy"
    bank_path = round_dir / bank_name
    labeled = np.load(round_dir / "labeled_indices.npy", allow_pickle=False)
    residuals = pd.read_csv(calibration / "out_of_fold.csv", dtype={"sample_id": str})
    if (fit["test_truth_access_count"] or selection["test_truth_access_count"] or covariance["test_truth_access_count"]
            or sha256_file(round_dir / "fit_receipt.json") != selection["fit_receipt_sha256"]
            or sha256_file(bank_path) != selection["files"][bank_name]
            or sha256_file(round_dir / "labeled_indices.npy") != fit["files"]["labeled_indices.npy"]
            or sha256_file(calibration / "out_of_fold.csv") != covariance["OOF_csv_sha256"]
            or ids_hash(residuals.sample_id) != covariance["labeled_ids_hash"]
            or seq.stable_hash(residuals.sample_id.tolist()) != fit["labeled_ids_hash"]
            or fit["active_labels"] != len(residuals) or len(residuals) != len(labeled)):
        raise RuntimeError("Covariance and Jacobian receipts refer to different supports")
    bank = np.load(bank_path, allow_pickle=False)
    base = {"seed": fit["seed"], "active_labels": len(labeled), "scheme": covariance["scheme"],
            "gradient_sha256": sha256_file(bank_path), "calibration_sha256": sha256_file(calibration / "crossfit_receipt.json")}
    return [{**base, **row} for row in replay(bank, len(labeled), covariance["noise"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(2):
        table = pd.DataFrame(audit_case(args.round_dir, args.calibration))
    seq._write_csv_once(args.output, table)


if __name__ == "__main__":
    main()
