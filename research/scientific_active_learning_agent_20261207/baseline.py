"""Run the original Current-U Gradient-IVR as a same-device N0 control."""

import argparse
import fcntl
import os
from pathlib import Path
import time

import torch

from .device_records import seal_refit_device
from .track_b_purellm import runner as common

source = common.source


def run(args, packages, uuid):
    stage, _ = common.qualification(args, packages, uuid)
    first = args.output / "trajectories"
    target = (args.target - 333) // 32
    for seed in args.seeds:
        if time.time() + 150 >= args.deadline_unix:
            break
        context = source.seq.SequentialSeedContext(seed, source.admission.formal_partition(seed),
                                                   args.output / "contexts" / str(seed), source.PREREG)
        admitted = source.v4.admit_origin(args, context, "common", 0, stage)
        state = source.v4.PairedTrajectory("current_ivr", context, first / f"N0-{seed}",
                                           args.anchor_root, admitted, 0, {})
        state.restore(target)
        while state.round < target and time.time() + 150 < args.deadline_unix:
            next_fit = state.root / f"round_{state.round + 1:02d}" / "fit_receipt.json"
            new_fit = not next_fit.is_file()
            state.step()
            if new_fit:
                seal_refit_device(args.output, next_fit, args.method, seed, state.round, uuid, args.hardware_parity)
            print(f"N0 seed {seed} committed L{333 + 32 * state.round}", flush=True)
        if (state.round == target and not (state.directory / "fit_receipt.json").is_file()
                and time.time() + 150 < args.deadline_unix):
            state.fit_current()
            seal_refit_device(args.output, state.directory / "fit_receipt.json", args.method,
                              seed, state.round, uuid, args.hardware_parity)
            print(f"N0 seed {seed} recovered and committed L{args.target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "source", "anchor-root", "stage-a", "lease-root"):
        parser.add_argument(f"--{key}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--hardware-parity", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=common.SEEDS, default=common.SEEDS)
    parser.add_argument("--target", type=int, choices=range(365, 654, 32), default=653)
    parser.add_argument("--deadline-unix", type=int, required=True)
    args = parser.parse_args()
    args.method = "N0"
    if args.output.is_relative_to(args.source) or args.source.is_relative_to(args.output):
        parser.error("new outputs and historical Task D must be disjoint")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cuda = source.cuda
    uuid = cuda.bind_cuda_before_runtime(args.gpu)
    if args.lease_root.name != uuid:
        parser.error("lease directory must match the inspected card")
    source.check_inputs()
    args.output.mkdir(parents=True, exist_ok=True)
    legacy = cuda.legacy_adapter()
    with (args.output / ".N0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with cuda.physical_gpu_lease(args.lease_root, args.gpu):
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, uuid)
            if torch.cuda.get_device_capability(device) != (8, 0):
                raise RuntimeError("a qualified A100 is required")
            with legacy.cuda_adapter(device):
                run(args, packages, uuid)


if __name__ == "__main__":
    main()
