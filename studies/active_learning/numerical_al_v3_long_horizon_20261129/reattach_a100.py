"""Qualify attachment to the original V3 A100 after its SSH instance changes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.training.predictor import atomic_json

from studies.active_learning.numerical_al_v2_20261127 import run_cuda
from studies.active_learning.numerical_al_v2_20261127.states import PREREG, check_inputs, load_model
from studies.active_learning.numerical_al_v2_20261127.run_a100_stage_a import same_uuid
from studies.active_learning.numerical_al_v3_long_horizon_20261129.admission import formal_partition
from studies.active_learning.numerical_al_v3_long_horizon_20261129.run_v3 import METHODS, SEEDS, CONFIG, verify_frozen_config


def read(path):
    return json.loads(path.read_text())


def verify(args):
    queue_path = args.run_root / "queue_contract.json"
    queue = read(queue_path)
    stage_a = read(args.stage_a / "queue_contract.json")
    verify_frozen_config(stage_a)
    expected = queue["gpu_uuid"]
    if (not same_uuid(run_cuda.physical_gpu_uuid(args.gpu), expected)
            or not same_uuid(stage_a["gpu_uuid"], expected)
            or queue["frozen_config_sha256"] != sha256_file(CONFIG)):
        raise RuntimeError("the registered A100 physical device or frozen configuration changed")
    check_inputs()
    legacy = run_cuda.legacy_adapter()
    _, packages = legacy.frozen_inputs()
    if packages != stage_a["packages"] or packages != queue["packages"]:
        raise RuntimeError("the registered scientific software environment changed")
    rows = []
    with run_cuda.physical_gpu_lease(args.lease_root, args.gpu), TemporaryDirectory() as scratch:
        device = legacy.configure_device()
        run_cuda.verified_cuda_uuid(device, expected)
        if torch.cuda.get_device_name(device) != stage_a["gpu"]:
            raise RuntimeError("the GPU model changed")
        with legacy.cuda_adapter(device):
            for seed in SEEDS:
                context = seq.SequentialSeedContext(seed, formal_partition(seed), Path(scratch) / str(seed), PREREG)
                for method in METHODS:
                    directory = args.run_root / "rounds" / f"{method}-{seed}" / "round_11"
                    record = read(directory / "fit_receipt.json")
                    if (record["method"], record["seed"], record["active_labels"], record["test_truth_access_count"]) != (method, seed, 685, 0):
                        raise RuntimeError(f"invalid sealed L685 fit: {directory}")
                    for name in ("model/best.pt", "validation_indices.npy", "validation_predictions.npy"):
                        if sha256_file(directory / name) != record["files"][name]:
                            raise RuntimeError(f"sealed input changed: {directory / name}")
                    rows_at_validation = context.roles["validation"]
                    saved_rows = np.load(directory / "validation_indices.npy", allow_pickle=False)
                    if not np.array_equal(saved_rows, rows_at_validation):
                        raise RuntimeError("ordered development rows changed")
                    expected_outputs = np.load(directory / "validation_predictions.npy", allow_pickle=False)
                    model = load_model(directory / "model/best.pt", record["fit"]["checkpoint_state_hash"])
                    outputs = run_cuda.predict(model, context, rows_at_validation)
                    metrics = point_metrics(context.validation_truth, outputs, context.preprocessing["target_scales"])
                    baseline = record["validation"]["combined_normalized_rmse"]
                    delta = abs(metrics["combined_normalized_rmse"] - baseline)
                    if (outputs.shape != expected_outputs.shape or not metrics["all_outputs_finite"]
                            or delta > 2e-7 or not np.allclose(outputs, expected_outputs, atol=1e-4, rtol=1e-5)):
                        raise RuntimeError(f"same-A100 frozen L685 forward differs: {method}-{seed}, delta={delta}")
                    rows.append({"method": method, "seed": seed, "labels": 685,
                                 "fit_receipt_sha256": sha256_file(directory / "fit_receipt.json"),
                                 "checkpoint_sha256": record["fit"]["checkpoint_sha256"],
                                 "prediction_max_abs_difference": float(np.max(np.abs(outputs - expected_outputs))),
                                 "combined_nrmse_abs_difference": delta})
    return {"status": "PASS", "checked_utc": datetime.now(timezone.utc).isoformat(), "gpu_uuid": expected,
            "packages": packages, "source_queue_sha256": sha256_file(queue_path), "checkpoint_forwards": len(rows),
            "new_fits": 0, "new_label_reveals": 0, "test_truth_access_count": 0, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--stage-a", type=Path, required=True)
    parser.add_argument("--lease-root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = verify(args)
    atomic_json(args.output, receipt)
    print(json.dumps({key: receipt[key] for key in ("status", "gpu_uuid", "checkpoint_forwards", "new_fits")}))


if __name__ == "__main__":
    main()
