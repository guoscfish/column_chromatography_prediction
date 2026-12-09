"""Build receipt-bound trajectory gradient banks using the CPU chunk extractor."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from src.qgeognn_al.active_learning_v2.gradient_features import state_dict_hash
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.models.qgeognn_v2 import load_predictor_checkpoint
from studies.active_learning.numerical_al_v2_20261127 import gradients
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr

from .selectors import trajectory_ivr

CONFIG_PATH = Path(__file__).with_name("FROZEN_CONFIG.json")
CONFIG = json.loads(CONFIG_PATH.read_text())
STAGE_MAP_WIDTH = CONFIG["trajectory"]["stage_sketch_width"]
A0_MAP_WIDTH = CONFIG["trajectory"]["a0_sketch_width"]
SEED_OFFSET = CONFIG["trajectory"]["mapping_seed_offset"]
BATCH_SIZE = CONFIG["batch_size"]
FORWARD_ROWS = 4
R_TOL = 1e-4
A_TOL = 1e-4
FROBENIUS_TOL = 1e-5


class FastTrajectoryQualificationError(RuntimeError):
    """The CPU extraction engine needs the existing GPU row fallback."""

    def __init__(self, description, detail):
        self.detail = detail
        super().__init__(f"{description}: {json.dumps(detail, sort_keys=True, allow_nan=False)}")


def _cpu_raw(model, context, ordered, keys, engine, batch_size):
    # The CUDA adapter patches predictor.loader_pair. These batches stay on CPU.
    atom = DataLoader([context.atom[int(i)] for i in ordered], batch_size=batch_size, shuffle=False)
    angle = DataLoader([context.angle[int(i)] for i in ordered], batch_size=batch_size, shuffle=False)
    return gradients.extract_bank(model, zip(atom, angle, strict=True), ordered, maps=keys, engine=engine)


def _compare(observed, expected, width):
    expected = np.asarray(expected)
    if expected.shape != observed.shape or expected.shape[-1] != width or not np.isfinite(expected).all():
        raise FastTrajectoryQualificationError("Invalid row-oracle gradient shape or values",
                                               {"observed_shape": list(observed.shape),
                                                "reference_shape": list(expected.shape), "width": width})
    left = observed.astype(np.float64)
    right = expected.astype(np.float64)
    difference = left - right
    frobenius = float(np.linalg.norm(difference) / max(float(np.linalg.norm(right)), 1e-30))
    passed = bool(frobenius <= FROBENIUS_TOL and np.allclose(left, right, rtol=R_TOL, atol=A_TOL))
    return {"passed": passed, "relative_frobenius": frobenius,
            "max_absolute": float(np.max(np.abs(difference))), "rows": len(left)}


def _pilot_batch_orders(banks, labeled, pool):
    orders = {
        "A0_best_512": select_gradient_ivr(banks[-1], labeled, pool, batch_size=BATCH_SIZE),
        "best_128": select_gradient_ivr(banks[-2], labeled, pool, batch_size=BATCH_SIZE),
        "trajectory_kernel": trajectory_ivr("trajectory_kernel", banks[:-1], labeled, pool, batch_size=BATCH_SIZE),
        "trajectory_marginal": trajectory_ivr("trajectory_marginal", banks[:-1], labeled, pool, batch_size=BATCH_SIZE),
    }
    return {name: item["selected_canonical_indices"] for name, item in orders.items()}


def _validate_raw(bank, n, width):
    if bank.shape != (n, 2, width) or bank.dtype != np.float32 or not np.isfinite(bank).all():
        raise RuntimeError("Invalid CPU gradient bank dimensions, units, or dtype")


def _compute(context, stages, labeled, pool, scales, seed, gpu_oracle):
    ordered = np.r_[labeled, pool]
    spots = np.linspace(0, len(ordered) - 1, num=32, dtype=np.intp)
    rng = np.random.default_rng(seed + 7_000_003)
    pilot_l = np.sort(rng.choice(len(labeled), 16, replace=False))
    pilot_u = np.sort(rng.choice(len(pool), 64, replace=False)) + len(labeled)
    pilot = np.r_[pilot_l, pilot_u]
    oracle_positions = np.union1d(spots, pilot)
    oracle_spots = np.searchsorted(oracle_positions, spots)
    oracle_pilot = np.searchsorted(oracle_positions, pilot)

    audit, raw_banks, pilot_gpu = [], [], []
    for stage_index, record in enumerate(stages):
        path, digest, tensor_sha = record
        widths = (STAGE_MAP_WIDTH, A0_MAP_WIDTH) if stage_index == len(stages) - 1 else (STAGE_MAP_WIDTH,)
        keys = [(width, seed + SEED_OFFSET) for width in widths]
        started = time.perf_counter()
        model = load_predictor_checkpoint(path, device="cpu")
        if state_dict_hash(model) != tensor_sha:
            raise ValueError(f"Gradient checkpoint tensor digest mismatch: {path}")
        raw_chunk = _cpu_raw(model, context, ordered, keys, "chunk", FORWARD_ROWS)
        extract_seconds = time.perf_counter() - started
        qualification_started = time.perf_counter()
        cpu_row = _cpu_raw(model, context, ordered[spots], keys, "row", 1)
        gpu_started = time.perf_counter()
        gpu_row = gpu_oracle(record, ordered[oracle_positions], keys)
        gpu_seconds = time.perf_counter() - gpu_started
        for offset, key in enumerate(keys):
            width = key[0]
            bank = raw_chunk[key]
            _validate_raw(bank, len(ordered), width)
            gpu = np.asarray(gpu_row[key])
            if gpu.shape != (len(oracle_positions), 2, width) or not np.isfinite(gpu).all():
                raise FastTrajectoryQualificationError("Invalid GPU oracle gradient",
                                                       {"stage_index": stage_index, "width": width,
                                                        "shape": list(gpu.shape)})
            comparisons = {
                "cpu_chunk_vs_cpu_row": _compare(bank[spots], cpu_row[key], width),
                "cpu_chunk_vs_gpu_row": _compare(bank[spots], gpu[oracle_spots], width),
            }
            if any(not item["passed"] for item in comparisons.values()):
                raise FastTrajectoryQualificationError("CPU bank failed raw row equivalence",
                                                       {"stage_index": stage_index, "stage": path.name,
                                                        "width": width, **comparisons})
            pilot_gpu.append(gpu[oracle_pilot] / scales)
            raw_banks.append(bank)
            audit.append({
                "snapshot_sha256": digest, "width": width, "reused": False,
                "seconds": time.perf_counter() - started if offset == 0 else 0.0,
                "backend": {"engine": "cpu_chunk", "batch_size": FORWARD_ROWS, **comparisons,
                            "cpu_extract_seconds": extract_seconds if offset == 0 else 0.0,
                            "qualification_seconds": time.perf_counter() - qualification_started if offset == 0 else 0.0,
                            "gpu_oracle_seconds": gpu_seconds if offset == 0 else 0.0,
                            "gpu_oracle_rows": len(oracle_positions) if offset == 0 else 0,
                            "shared_backward_with_best_128": offset > 0},
            })
        print(f"CPU_GRADIENT_PROBE_PASSED seed={seed} L{len(labeled)} stage={path.name} widths={widths}", flush=True)

    cpu_orders = _pilot_batch_orders([bank[pilot] / scales for bank in raw_banks],
                                     ordered[pilot_l], ordered[pilot_u])
    gpu_orders = _pilot_batch_orders(pilot_gpu, ordered[pilot_l], ordered[pilot_u])
    overlaps = {key: len(set(cpu_orders[key]) & set(gpu_orders[key])) for key in cpu_orders}
    if cpu_orders != gpu_orders:
        raise FastTrajectoryQualificationError("CPU bank failed ordered B32 pilot equivalence",
                                               {"overlap": overlaps,
                                                "exact_order": {k: cpu_orders[k] == gpu_orders[k] for k in cpu_orders}})
    for item in audit:
        item["backend"]["pilot_ordered_b32"] = {
            "order_matches_gpu_row": {key: True for key in cpu_orders},
            "num_labeled": len(pilot_l), "num_candidates": len(pilot_u),
            "labeled_canonical_indices_sha256": stable_hash(ordered[pilot_l].tolist()),
            "candidate_canonical_indices_sha256": stable_hash(ordered[pilot_u].tolist()),
            "batch_canonical_indices_sha256": {key: stable_hash(ids) for key, ids in cpu_orders.items()},
            "uniform_probe_canonical_indices_sha256": stable_hash(ordered[spots].tolist()),
        }
    return raw_banks, audit


def cpu_trajectory_banks(context, stage_records, labeled, pool, seed, cache_root, gpu_oracle):
    """Return four normalized 128-wide banks plus the last checkpoint at width 512.

    Input checkpoint records are an ordered (path, byte SHA-256, tensor SHA-256)
    sequence. The callback gpu_oracle(record, canonical_indices, keys) must
    return a mapping from (width, seed) to the raw, ordered GPU row-level
    Jacobian sketch. Qualification errors allow the caller to fall back to
    the original CUDA engine. Checkpoint and cache corruption are hard errors.
    """
    roles = [np.asarray(values) for values in (labeled, pool)]
    if any(ids.ndim != 1 or ids.dtype.kind not in "iu" for ids in roles):
        raise ValueError("Expected integer canonical L/U vectors")
    labeled, pool = roles
    ordered = np.r_[labeled, pool]
    stages = [(Path(path), digest, tensor_sha) for path, digest, tensor_sha in stage_records]
    if len(stages) != 4 or seed != context.seed or len(labeled) < 16 or len(pool) < 64:
        raise ValueError("Expected four stages and sufficient same-seed support for the 16/64 pilot")
    if (len(np.unique(ordered)) != len(ordered) or np.min(ordered) < 0 or np.max(ordered) >= len(context.atom)
            or set(ordered.tolist()) != set(context.outer.tolist())):
        raise ValueError("The CPU bank requires the complete ordered legal L/U state")
    if any(torch.count_nonzero(context.atom[int(i)].y) for i in ordered):
        raise ValueError("A non-sentinel target was supplied to the CPU extraction context")
    scales = np.array([context.preprocessing["target_scales"][key] for key in ("V1", "V2")],
                      dtype=np.float64)[None, :, None]
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Invalid frozen L333 endpoint scales")
    for path, digest, _ in stages:
        if sha256_file(path) != digest:
            raise ValueError(f"Gradient checkpoint bytes differ: {path}")

    if cache_root is None:
        raw, audit = _compute(context, stages, labeled, pool, scales, seed, gpu_oracle)
        return [bank / scales for bank in raw], audit

    contract = {
        "algorithm_sha256": sha256_file(Path(__file__)),
        "config_sha256": sha256_file(CONFIG_PATH),
        "pilot_selector_sha256": sha256_file(Path(__file__).with_name("selectors.py")),
        "historical_extractor_sha256": sha256_file(Path(gradients.__file__)),
        "context_sha256": stable_hash(context.context_contract), "seed": seed,
        "checkpoint_sha256": [[digest, tensor_sha] for _, digest, tensor_sha in stages],
        "ordered_l_sha256": stable_hash(context.ids(labeled)),
        "ordered_u_sha256": stable_hash(context.ids(pool)),
        "scales": scales.ravel().tolist(), "torch_version": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(), "platform": platform.platform(),
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid) if torch.cuda.is_available() else None,
    }
    widths = [STAGE_MAP_WIDTH] * len(stages) + [A0_MAP_WIDTH]
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    destination = cache_root / f"cpu-trajectory-{stable_hash(contract)}"
    with destination.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            receipt = json.loads((destination / "receipt.json").read_text())
            cache_path = destination / "banks.npz"
            if receipt["contract"] != contract or receipt["file_sha256"] != sha256_file(cache_path):
                raise RuntimeError(f"Corrupt V5 trajectory cache: {destination}")
            with np.load(cache_path, allow_pickle=False) as stored:
                raw = [stored[f"stage_{i}"] for i in range(len(widths))]
            audit = [{**item, "reused": True, "seconds": 0.0,
                      "backend": {**item["backend"], "receipt_reused": True}} for item in receipt["audit"]]
        else:
            raw, audit = _compute(context, stages, labeled, pool, scales, seed, gpu_oracle)
            with tempfile.TemporaryDirectory(prefix=".cpu-trajectory-", dir=cache_root) as temporary:
                staging = Path(temporary) / "payload"
                staging.mkdir()
                cache_path = staging / "banks.npz"
                np.savez(cache_path, **{f"stage_{i}": bank for i, bank in enumerate(raw)})
                receipt = {"contract": contract, "file_sha256": sha256_file(cache_path), "audit": audit}
                (staging / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
                staging.rename(destination)
    for bank, width in zip(raw, widths, strict=True):
        _validate_raw(bank, len(ordered), width)
    return [bank / scales for bank in raw], audit
