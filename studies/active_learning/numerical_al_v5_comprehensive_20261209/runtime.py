"""Verify the CUDA runtime and acquire the existing UUID-level GPFS lease."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

from threadpoolctl import threadpool_limits

from src.qgeognn_al.artifacts import sha256_file
from research.scientific_active_learning_agent_20261207.track_b_purellm.runner import _parity_ok
from ..numerical_al_v2_20261127 import run_cuda as cuda
from ..numerical_al_v2_20261127.states import check_inputs


def add_device_arguments(parser):
    parser.add_argument("--gpu", type=int, required=True)
    for name in ("lease-file", "hardware-parity", "parity-source"):
        parser.add_argument(f"--{name}", type=Path, required=True)


@contextmanager
def qualified_device(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    uuid = cuda.bind_cuda_before_runtime(args.gpu)
    check_inputs()
    lease = args.lease_file.resolve(strict=True)
    if lease.parent.name != uuid or list(lease.parent.glob("physical-gpu-*.lock")) != [lease]:
        raise RuntimeError("Expected the original, sole shared GPFS lease for the physical GPU UUID")
    legacy = cuda.legacy_adapter()
    with lease.open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        processes = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True
        )
        if any(line.split(",")[0].strip() == uuid for line in processes.splitlines()):
            raise RuntimeError("An active GPU process already owns CUDA compute")
        _, packages = legacy.frozen_inputs()
        parity = json.loads(args.hardware_parity.read_text())
        source = json.loads((args.parity_source / "contract.json").read_text())
        options = SimpleNamespace(source=args.parity_source, hardware_parity=args.hardware_parity)
        if parity["packages"] != packages or not _parity_ok(options, uuid, source):
            raise RuntimeError("Five-seed physical CUDA parity receipts or dependency versions differ")
        device = legacy.configure_device()
        cuda.verified_cuda_uuid(device, uuid)
        with legacy.cuda_adapter(device), threadpool_limits(2):
            yield {
                "gpu_uuid": uuid, "packages": packages, "lease_file": str(lease),
                "hardware_parity_sha256": sha256_file(args.hardware_parity),
            }
