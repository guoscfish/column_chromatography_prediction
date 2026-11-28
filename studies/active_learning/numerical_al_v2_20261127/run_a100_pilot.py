"""Run the seed 157 validation-only Ensemble-IVR/Hybrid pair on one A100."""

from __future__ import annotations

import argparse
import fcntl
from pathlib import Path

import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.artifacts import sha256_file

from .run_cuda import bind_cuda_before_runtime, legacy_adapter, physical_gpu_lease, verified_cuda_uuid, window
from .states import CONFIG, STUDY, check_inputs
from .summarize_cuda_windows import read_window, summarize


SEED = 157
METHODS = ("hybrid", "ensemble_ivr32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    for name in ("anchor-root", "lease-root", "smoke", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    gpu_uuid = bind_cuda_before_runtime(args.gpu)
    args.output = args.output.resolve()
    smoke_path = args.smoke.resolve()
    if (args.output.parent != smoke_path.parent.parent
            or args.output == smoke_path.parent
            or any(args.output.is_relative_to(path.resolve()) for path in (args.anchor_root, args.lease_root, STUDY))):
        parser.error("the pilot must use an isolated directory beside the A100 qualification directory")
    smoke = seq._json(smoke_path)
    if (smoke["source_seed"] != SEED
            or smoke["gpu_uuid"].lower().removeprefix("gpu-") != gpu_uuid.lower().removeprefix("gpu-")
            or not smoke["gpu_name"].startswith("NVIDIA A100")
            or not smoke["deterministic_algorithms"] or not smoke["results"]["row_repeat_bitwise"]
            or smoke["new_model_fits"] != 0 or smoke["test_truth_access_count"] != 0):
        raise RuntimeError("the pilot requires a matching A100 CUDA smoke receipt")
    check_inputs()
    args.output.mkdir(parents=True, exist_ok=True)
    windows = args.output / "windows"
    legacy = legacy_adapter()
    with (args.output / ".pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with physical_gpu_lease(args.lease_root, args.gpu) as expected_uuid:
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            verified_cuda_uuid(device, expected_uuid)
            if torch.cuda.get_device_name(device) != smoke["gpu_name"] or packages != smoke["python_packages"]:
                raise RuntimeError("A100 device or package versions changed after the smoke test")
            seq._write_json_once(args.output / "pilot_contract.json", {
                "scope": "A100 matched one-seed validation pilot",
                "seed": SEED, "methods": list(METHODS), "budgets": CONFIG["stage_a"]["budgets"],
                "gpu": smoke["gpu_name"], "gpu_uuid": gpu_uuid,
                "frozen_config_sha256": sha256_file(STUDY / "FROZEN_CONFIG.json"),
                "smoke_sha256": sha256_file(smoke_path),
                "source_checkpoint_sha256": smoke["source_checkpoint_sha256"],
                "main_fit_limit": 6, "new_auxiliary_fit_limit": 8, "test_truth_access_count": 0,
            })
            with legacy.cuda_adapter(device):
                for method in METHODS:
                    output = windows / f"{method}-{SEED}"
                    if not (output / "completed.json").exists():
                        output.mkdir(parents=True, exist_ok=True)
                        worker = argparse.Namespace(
                            stage="A", method=method, seed=SEED, anchor_root=args.anchor_root,
                            output=output, vjp_proof=None, anchor_cache=None, continue_verified_hardware=None,
                        )
                        window(worker, device, packages)

        rows = []
        for method in METHODS:
            path = windows / f"{method}-{SEED}"
            contract = seq._json(path / "run_contract.json")
            completion = seq._json(path / "completed.json")
            if (contract["gpu"] != smoke["gpu_name"]
                    or contract["gpu_uuid"].lower().removeprefix("gpu-") != gpu_uuid.lower().removeprefix("gpu-")
                    or contract["source_checkpoint_sha256"] != smoke["source_checkpoint_sha256"]
                    or completion["auxiliary_new_fits"] != 4 or completion["auxiliary_reused_fits"] != 2):
                raise RuntimeError(f"pilot hardware, anchor or ensemble contract differs: {method}")
            rows.extend(read_window(windows, "A", method, SEED))
        raw = pd.DataFrame(rows)
        _, paired = summarize(raw, "A")
        raw.to_csv(args.output / "validation_points.csv", index=False)
        paired.to_csv(args.output / "paired_metrics.csv", index=False)
        print("A100 matched pilot complete", flush=True)


if __name__ == "__main__":
    main()
