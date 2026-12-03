"""Apply the archived five-seed CUDA parity experiment to the requested physical GPU."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v2_20261127 import run_cuda
from ..numerical_al_v2_20261127.run_a100_stage_a import same_uuid
from ..numerical_al_v3_long_horizon_20261129 import qualify_second_a100 as archived

CONFIG = Path(__file__).with_name("FROZEN_CONFIG.json")
ARCHIVED_PROGRAM = "8388d613aef831717eb1a16e92ee0e974a447f0fd73a031f670b0eb021bc1b04"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("run-root", "stage-a", "anchor-root", "lease-root", "output"):
        parser.add_argument(f"--{option}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--gpu", required=True, type=int)
    args = parser.parse_args()
    if sha256_file(Path(archived.__file__)) != ARCHIVED_PROGRAM:
        raise RuntimeError("archived CUDA qualifier differs")
    gpu_uuid = run_cuda.physical_gpu_uuid(args.gpu)
    if not same_uuid(gpu_uuid, args.gpu_uuid):
        raise RuntimeError("physical UUID no longer matches the inspected device")
    if args.lease_root.name != gpu_uuid:
        raise RuntimeError("shared lease must be scoped to the verified physical UUID")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    binding = {
        "frozen_config_sha256": sha256_file(CONFIG),
        "v4_qualifier_sha256": sha256_file(Path(__file__)),
        "historical_qualifier_sha256": ARCHIVED_PROGRAM,
        "gpu_uuid": gpu_uuid,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    archived.seq._write_json_once(args.output / "v4_qualification_contract.json", binding)
    with patch.object(archived, "SECOND_A100", gpu_uuid):
        status = archived.qualify(args)
    report = args.output / "hardware_parity.json"
    if report.is_file():
        evidence = archived.read_json(report)
        seeds = [archived.read_json(args.output / f"seed_{seed}" / "seed_parity.json")
                 for seed in archived.SEEDS]
        atomic_json(args.output / "v4_hardware_qualification.json", {
            **binding,
            "status": evidence["status"],
            "packages": evidence["packages"],
            "reference_replay_receipt_sha256": sha256_file(report),
            "reference_gpu_uuid": evidence["original_gpu_uuid"],
            "parity_fits": evidence["parity_refits"],
            "passed_seeds": evidence["passed_seeds"],
            "mean_absolute_combined_nrmse_delta": evidence["mean_absolute_combined_nrmse_delta"],
            "all_replay_tensors_exact": all(row["checkpoint_tensors_equal"] for row in seeds),
            "historical_curve_splicing_authorized": False,
            "test_truth_access_count": 0,
        })
    return status


if __name__ == "__main__":
    raise SystemExit(main())
