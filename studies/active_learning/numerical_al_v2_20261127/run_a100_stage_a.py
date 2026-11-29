"""Run the Stage A candidates and all controls on the same A100."""

from __future__ import annotations

import argparse
import fcntl
from pathlib import Path

import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .run_cuda import bind_cuda_before_runtime, legacy_adapter, physical_gpu_lease, verified_cuda_uuid, window
from .states import CONFIG, STUDY, check_inputs
from .summarize_cuda_windows import read_window, reference_round, summarize


SETUP = CONFIG["stage_a"]
SEEDS = SETUP["seeds"]
PILOT_METHODS = ("hybrid", "ensemble_ivr32")
OTHER_METHODS = ("random", "cw_lcmd", "qbc32", "core_set32", "gradient_ivr32", "emcm_mse32")
PLAN = [(method, seed) for seed in SEEDS for method in PILOT_METHODS]
PLAN += [(method, seed) for method in OTHER_METHODS for seed in SEEDS]


def same_uuid(left, right):
    return left.lower().removeprefix("gpu-") == right.lower().removeprefix("gpu-")


def collect_window(windows, method, seed, gpu_name, gpu_uuid, packages):
    rows = read_window(windows, "A", method, seed)
    if rows is None:
        raise RuntimeError(f"no complete window for {method}-{seed}")
    path = windows / f"{method}-{seed}"
    contract = seq._json(path / "run_contract.json")
    completion = seq._json(path / "completed.json")
    expected_aux = (4, 2) if method in {"hybrid", "qbc32", "ensemble_ivr32", "emcm_mse32"} else (0, 0)
    if (contract["gpu"] != gpu_name or not same_uuid(contract["gpu_uuid"], gpu_uuid)
            or contract["cuda_environment"] != packages or contract["vjp_proof_sha256"] is not None
            or (completion["auxiliary_new_fits"], completion["auxiliary_reused_fits"]) != expected_aux):
        raise RuntimeError(f"window hardware or fit counts changed: {path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    for name in ("anchor-root", "lease-root", "smoke", "pilot", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    for name in ("anchor_root", "lease_root", "smoke", "pilot", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if (args.output.parent != args.pilot.parent or args.output.parent != args.smoke.parent.parent
            or args.output in (args.pilot, args.smoke.parent)
            or any(args.output.is_relative_to(path) for path in (args.anchor_root, args.lease_root, STUDY))):
        parser.error("use an isolated A100 output directory beside the pilot and qualification")
    gpu_uuid = bind_cuda_before_runtime(args.gpu)
    smoke = seq._json(args.smoke)
    pilot = seq._json(args.pilot / "pilot_contract.json")
    gpu_name = smoke["gpu_name"]
    packages = smoke["python_packages"]
    config_sha = sha256_file(STUDY / "FROZEN_CONFIG.json")
    if (not gpu_name.startswith("NVIDIA A100") or not same_uuid(smoke["gpu_uuid"], gpu_uuid)
            or smoke["source_seed"] != SEEDS[0] or not smoke["deterministic_algorithms"]
            or not smoke["results"]["row_repeat_bitwise"] or smoke["new_model_fits"]
            or smoke["test_truth_access_count"] or pilot["test_truth_access_count"]
            or pilot["gpu"] != gpu_name or not same_uuid(pilot["gpu_uuid"], gpu_uuid)
            or pilot["smoke_sha256"] != sha256_file(args.smoke) or pilot["frozen_config_sha256"] != config_sha
            or (args.pilot / "exit_code").read_text().strip() != "0"):
        raise RuntimeError("the A100 device and pilot must match the existing qualification")
    check_inputs()
    anchor_hashes = {str(seed): reference_round("A", seed)["checkpoint_sha256"] for seed in SEEDS}
    if anchor_hashes[str(SEEDS[0])] != smoke["source_checkpoint_sha256"]:
        raise RuntimeError("the CUDA smoke is not bound to the frozen seed-157 anchor")
    args.output.mkdir(parents=True, exist_ok=True)
    windows = args.output / "windows"
    windows.mkdir(exist_ok=True)
    legacy = legacy_adapter()
    with (args.output / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior_contracts = {}
        for method in PILOT_METHODS:
            key = f"{method}-{SEEDS[0]}"
            target = args.pilot / "windows" / key
            collect_window(target.parent, method, SEEDS[0], gpu_name, gpu_uuid, packages)
            previous = seq._json(target / "run_contract.json")["study_source_sha256"]
            for name in ("states.py", "emcm.py", "gradients.py", "posterior.py", "numerical_selectors.py"):
                if previous[name] != sha256_file(STUDY / name):
                    raise RuntimeError(f"the reused pilot has different numerical source: {name}")
            prior_contracts[key] = sha256_file(target / "run_contract.json")
            link = windows / key
            if not link.is_symlink():
                link.symlink_to(target, target_is_directory=True)
            if link.resolve() != target:
                raise RuntimeError(f"reused window does not point to the sealed pilot: {link}")
        seq._write_json_once(args.output / "queue_contract.json", {
            "scope": "A100 same-device Stage A with refitted Random, Hybrid and CW-LCMD",
            "seeds": SEEDS, "worklist": [f"{method}-{seed}" for method, seed in PLAN],
            "budgets": SETUP["budgets"], "gpu": gpu_name, "gpu_uuid": gpu_uuid, "packages": packages,
            "frozen_config_sha256": config_sha, "smoke_sha256": sha256_file(args.smoke),
            "anchor_checkpoint_sha256": anchor_hashes, "reused_pilot_contracts": prior_contracts,
            "main_fit_limit": 120, "new_auxiliary_fit_limit": 80, "test_truth_access_count": 0,
        })
        status = args.output / "status.json"
        completed = []
        rows = []
        with physical_gpu_lease(args.lease_root, args.gpu) as expected_uuid:
            _, current_packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            verified_cuda_uuid(device, expected_uuid)
            if torch.cuda.get_device_name(device) != gpu_name or current_packages != packages:
                raise RuntimeError("the verified GPU or package environment changed")
            with legacy.cuda_adapter(device):
                for method, seed in PLAN:
                    key = f"{method}-{seed}"
                    output = windows / key
                    atomic_json(status, {"status": "RUNNING", "current": key, "completed": completed})
                    try:
                        if not (output / "completed.json").exists():
                            output.mkdir(parents=True, exist_ok=True)
                            worker = argparse.Namespace(
                                stage="A", method=method, seed=seed, anchor_root=args.anchor_root, output=output,
                                vjp_proof=None, anchor_cache=args.output / "shared_l333_gradients",
                                continue_verified_hardware=None,
                            )
                            window(worker, device, packages)
                        rows.extend(collect_window(windows, method, seed, gpu_name, gpu_uuid, packages))
                    except Exception:
                        atomic_json(status, {"status": "FAILED", "current": key, "completed": completed})
                        raise
                    completed.append(key)
                    print(f"A100 COMPLETE {len(completed)}/{len(PLAN)} {key}", flush=True)
        raw = pd.DataFrame(rows)
        totals, paired = summarize(raw, "A")
        raw.to_csv(args.output / "validation_points.csv", index=False)
        totals.to_csv(args.output / "window_metrics.csv", index=False)
        paired.to_csv(args.output / "paired_metrics.csv", index=False)
        atomic_json(status, {"status": "COMPLETE", "completed": completed, "main_fits": 120, "new_auxiliary_fits": 80})


if __name__ == "__main__":
    main()
