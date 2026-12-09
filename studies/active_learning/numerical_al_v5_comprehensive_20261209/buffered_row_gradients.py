"""Preserve singleton q50 autograd and buffer only the projected output bank."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.qgeognn_al.active_learning_v2 import runner
from src.qgeognn_al.active_learning_v2.gradient_features import countsketch_mapping
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json
from ..numerical_al_v2_20261127.gradients import extract_bank
from ..numerical_al_v2_20261127.states import CONFIG, load_model
from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from ..numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr
from .runtime import add_device_arguments, qualified_device


def singleton_batches(atom, angle, indices, *, stage=False):
    """Optionally stage the exact unmodified singleton batches before the first row."""
    stream = zip(*runner.loader_pair(atom, angle, indices, 1), strict=True)
    return tuple(stream) if stage else stream


def buffered_row_gradients(model, batches, indices, *, maps, outputs=(1, 4)):
    """Use original scalar VJPs, flat order and unchanged 2×P scatter for each row."""
    indices = tuple(int(i) for i in indices)
    maps = tuple(maps)
    if not indices or len(set(indices)) != len(indices) or not maps or not outputs:
        raise ValueError("Expected unique nonempty canonical indices and CountSketch maps")
    model.eval()
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    if len({(p.dtype, p.device) for p in parameters}) != 1:
        raise ValueError("The row bank needs trainable parameters with one common dtype and device")
    count = sum(p.numel() for p in parameters)
    device = parameters[0].device
    projections, banks = {}, {}
    for dimension, seed in maps:
        bucket, sign = countsketch_mapping(count, dimension, seed)
        key = dimension, seed
        projections[key] = (bucket[:count].to(device), sign[:count].to(device))
        banks[key] = parameters[0].new_empty((len(indices), len(outputs), dimension))

    for row, (canonical, (atom, angle)) in enumerate(zip(indices, batches, strict=True)):
        position = atom.canonical_position.detach().cpu().reshape(-1).tolist()
        prediction = model(atom, angle)[:, outputs].reshape(-1)
        if position != [canonical] or len(prediction) != len(outputs):
            raise ValueError("Singleton gradient canonical row or model output changed")
        gradients = []
        for endpoint in range(len(prediction)):
            parts = torch.autograd.grad(prediction[endpoint], parameters, allow_unused=True,
                                        retain_graph=endpoint + 1 < len(prediction))
            gradients.append(torch.cat([p.new_zeros(p.numel()) if g is None else g.flatten()
                                        for p, g in zip(parameters, parts, strict=True)]).detach())
        flat = torch.stack(gradients)
        for (dimension, seed), (bucket, sign) in projections.items():
            sketch = flat.new_zeros((len(flat), dimension))
            sketch.scatter_add_(1, bucket.expand(len(flat), -1), flat * sign)
            banks[(dimension, seed)][row].copy_(sketch)
    result = {key: bank.cpu().numpy() for key, bank in banks.items()}
    if any(not np.isfinite(value).all() for value in result.values()):
        raise RuntimeError("Non-finite Jacobian")
    return result


def compare(model, atom, angle, labeled, pool, scales, key, *, stage=False):
    """Measure both paths in the same process and require byte-identical full-pool B32 inputs."""
    rows = np.r_[labeled, pool]
    device = next(model.parameters()).device

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # Warm the same frozen singleton operations before timing either path.
    warm = rows[:min(8, len(rows))]
    extract_bank(model, singleton_batches(atom, angle, warm), warm, maps=(key,))
    sync()
    start = perf_counter()
    oracle = extract_bank(model, singleton_batches(atom, angle, rows), rows, maps=(key,))[key]
    sync()
    oracle_seconds = perf_counter() - start
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    batches = singleton_batches(atom, angle, rows, stage=stage)
    sync()
    staging_seconds = perf_counter() - start
    start = perf_counter()
    candidate = buffered_row_gradients(model, batches, rows, maps=(key,))[key]
    sync()
    candidate_seconds = perf_counter() - start
    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    oracle_bytes, candidate_bytes = oracle.tobytes(), candidate.tobytes()
    before = select_gradient_ivr(oracle / scales[None, :, None], labeled, pool)
    after = select_gradient_ivr(candidate / scales[None, :, None], labeled, pool)
    selected_a, selected_b = (result["selected_candidate_positions"] for result in (before, after))
    ordered_b32_equal = np.array_equal(selected_a, selected_b)
    scores_byte_equal = before["initial_scores"].tobytes() == after["initial_scores"].tobytes()
    bytes_equal = oracle_bytes == candidate_bytes
    passed = bytes_equal and ordered_b32_equal and scores_byte_equal
    return {"status": "PASS" if passed else "NO_GO", "device": str(device), "rows": len(rows),
            "map_key": list(key), "target_scales": scales.tolist(), "exact_singletons_staged": stage,
            "ordered_rows_sha256": stable_hash(rows.tolist()), "array_shape": list(candidate.shape),
            "array_dtype": str(candidate.dtype), "oracle_bank_sha256": sha256(oracle_bytes).hexdigest(),
            "buffered_bank_sha256": sha256(candidate_bytes).hexdigest(), "bank_byte_equal": bytes_equal,
            "max_absolute_bank_difference": float(np.max(np.abs(oracle - candidate))),
            "initial_scores_byte_equal": scores_byte_equal, "ordered_b32_equal": ordered_b32_equal,
            "oracle_ordered_b32_canonical": pool[selected_a].tolist(),
            "buffered_ordered_b32_canonical": pool[selected_b].tolist(),
            "oracle_seconds": oracle_seconds, "staging_seconds": staging_seconds,
            "buffered_seconds": candidate_seconds, "buffered_total_seconds": staging_seconds + candidate_seconds,
            "buffered_peak_allocated_bytes": peak_bytes, "new_fits": 0, "label_values_accessed": 0}


def _manifest(path):
    manifest = json.loads(path.read_text())
    sources = {}
    for name in ("checkpoint", "scrubbed_graphs", "labeled", "unlabeled"):
        entry = manifest[name]
        source = path.parent / entry["path"]
        if sha256_file(source) != entry["sha256"]:
            raise ValueError(f"Archived {name} SHA failed")
        sources[name] = source
    return manifest, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_arguments(parser)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage-singletons", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh qualification receipt path")
    with qualified_device(args) as hardware:
        manifest, files = _manifest(args.manifest)
        labeled, pool = (np.load(files[role], allow_pickle=False) for role in ("labeled", "unlabeled"))
        if (any(x.dtype.kind != "i" or x.ndim != 1 for x in (labeled, pool))
            or len(labeled) + len(pool) != 3330 or len(labeled) < 333 or len(pool) < 32):
            raise ValueError("Full-pool qualification requires ordered official outer train coordinates")
        split = formal_partition(manifest["seed"])
        l0, u0 = (split.loc[split.role.eq(role), "canonical_index"].to_numpy() for role in ("l0", "u0"))
        if (not np.array_equal(labeled[:len(l0)], l0) or len(np.unique(labeled)) != len(labeled)
            or not np.array_equal(pool, u0[~np.isin(u0, labeled)])
            or not np.all(np.isin(labeled[len(l0):], u0))):
            raise ValueError("Coordinates disagree with the original formal outer train partition")
        atom, angle = torch.load(files["scrubbed_graphs"], map_location="cpu", weights_only=False)
        if len(atom) != len(angle) or any(torch.count_nonzero(graph.y) for graph in atom if graph.y is not None):
            raise ValueError("Use the existing X-only graph source with all-zero target sentinels")
        saved = torch.load(files["checkpoint"], map_location="cpu", weights_only=False)
        scales = np.asarray([saved["preprocessing"]["target_scales"][key] for key in ("V1", "V2")])
        gradient = CONFIG["acquisition"]["gradient"]
        key = gradient["sketch_dimension"], manifest["seed"] + gradient["projection_seed_offset"]
        model = load_model(files["checkpoint"], manifest["checkpoint_state_sha256"])
        record = compare(model, atom, angle, labeled, pool, scales, key, stage=args.stage_singletons)
        record.update({"hardware": hardware, "input_manifest_sha256": sha256_file(args.manifest),
                       "implementation_sha256": sha256_file(Path(__file__)), "seed": manifest["seed"],
                       "oracle_code_sha256": sha256_file(Path(__file__).parents[1] / "numerical_al_v2_20261127/gradients.py"),
                       "budget": len(labeled)})
        atomic_json(args.output, record)
        print(json.dumps(record), flush=True)
    return 0 if record["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
