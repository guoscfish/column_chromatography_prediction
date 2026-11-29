"""Small real PyG CUDA VJP qualification on a fixed historical checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from src.qgeognn_al.active_learning_v2 import runner, sequential_runner as seq
from src.qgeognn_al.training.predictor import atomic_json

from .gradients import extract_bank
from .run_cuda import bind_cuda_before_runtime, legacy_adapter, physical_gpu_lease, verified_cuda_uuid
from .states import PREREG, check_inputs, load_model, snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--lease-root", type=Path, required=True)
    parser.add_argument("--anchor-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bind_cuda_before_runtime(args.gpu)
    seed = 157
    check_inputs()
    cuda = legacy_adapter()
    context = seq.SequentialSeedContext(seed, seq._partition(seed), args.output.parent / "context_157", PREREG)
    labeled, pool, checkpoint, anchor = snapshot(context, args.anchor_root, 0)
    positions = np.r_[labeled[:3], pool[:5]]
    mapping = (512, seed + 4_000_037)
    ledger = {}
    with physical_gpu_lease(args.lease_root, args.gpu) as expected_uuid:
        _, versions = cuda.frozen_inputs()
        device = cuda.configure_device()
        gpu_uuid = verified_cuda_uuid(device, expected_uuid)
        with cuda.cuda_adapter(device):
            model = load_model(checkpoint, anchor["checkpoint_state_hash"])

            def capture(engine, batch_size):
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                result = extract_bank(
                    model, zip(*runner.loader_pair(context.atom, context.angle, positions, batch_size)),
                    positions, maps=[mapping], engine=engine,
                )[mapping]
                torch.cuda.synchronize(device)
                ledger[engine] = {
                    "seconds": time.perf_counter() - start,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                }
                return result

            oracle = capture("row", 1)
            repeated = capture("chunk", 1)
            ledger["row_repeat_bitwise"] = bool(np.array_equal(oracle, repeated))
            for engine in ("chunk", "batched_vjp"):
                try:
                    other = capture(engine, 4)
                    diff = other - oracle
                    ledger[engine].update({
                        "max_absolute_error": float(np.max(np.abs(diff))),
                        "relative_frobenius_error": float(np.linalg.norm(diff) / max(np.linalg.norm(oracle), 1e-30)),
                        "within_tolerance": bool(np.allclose(oracle, other, atol=1e-4, rtol=1e-4)),
                    })
                except (NotImplementedError, RuntimeError) as error:
                    ledger[engine] = {"status": "FAILED", "reason": str(error)}
        atomic_json(args.output, {
            "source_checkpoint_sha256": anchor["checkpoint_sha256"],
            "source_state_hash": anchor["checkpoint_state_hash"],
            "source_seed": seed, "canonical_positions": positions.tolist(), "sketch": mapping,
            "python_packages": versions, "gpu_name": torch.cuda.get_device_name(device), "gpu_uuid": gpu_uuid,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "results": ledger, "new_model_fits": 0, "test_truth_access_count": 0,
        })


if __name__ == "__main__":
    main()
