"""Compare an original CPU row replay with a sealed V3 GPU Jacobian bank."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import torch

from src.qgeognn_al.active_learning_v2.gradient_features import state_dict_hash
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.models.qgeognn_v2 import load_predictor_checkpoint
from src.qgeognn_al.training.predictor import atomic_json, loader_pair
from ..numerical_al_v2_20261127.gradients import extract_bank
from ..numerical_al_v2_20261127.states import CONFIG
from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from ..numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr


def read(path):
    return json.loads(path.read_text())


def relative(cpu, gpu):
    delta = np.asarray(cpu, dtype=np.float64) - np.asarray(gpu, dtype=np.float64)
    return float(np.linalg.norm(delta.ravel()) / np.linalg.norm(np.asarray(gpu, dtype=np.float64).ravel()))


def errors(cpu, gpu):
    result = {"relative_frobenius": relative(cpu, gpu), "max_abs": float(np.max(np.abs(cpu - gpu))),
              "per_endpoint": [{"relative_frobenius": relative(cpu[:, i], gpu[:, i]),
                                "max_abs": float(np.max(np.abs(cpu[:, i] - gpu[:, i])))} for i in (0, 1)],
              "allclose_1e_minus_4": bool(np.allclose(cpu, gpu, atol=1e-4, rtol=1e-4)),
              "byte_equal": cpu.tobytes() == gpu.tobytes()}
    if cpu.dtype == gpu.dtype == np.float32:
        row_equality = np.all(cpu.view(np.uint32) == gpu.view(np.uint32), axis=(1, 2))
        result["rows_exact_by_bit"] = int(np.count_nonzero(row_equality))
    return result


def verify_files(root, names, declared):
    for name in names:
        if sha256_file(root / name) != declared[name]:
            raise ValueError(f"Sealed archive bytes changed at {root / name}")


def load_origin(source, seed):
    fit_path, selection_path = (source / name for name in ("fit_receipt.json", "selection_receipt.json"))
    fit, selection = read(fit_path), read(selection_path)
    acquisition = selection["acquisition_contract"]
    audit = acquisition["audit"]
    checkpoint = "model/best.pt"
    acquisition_files = "acquisition_artifacts/"
    bank_name, csv_name = (acquisition_files + name for name in ("gradient_bank.npy", "selected_next_batch.csv"))
    verify_files(source, ("labeled_indices.npy", "unlabeled_indices.npy", checkpoint), fit["files"])
    verify_files(source, (bank_name, csv_name, acquisition_files + "contract.json"), selection["files"])
    if (audit["gradient_backend"]["engine"] != "row" or selection["test_truth_access_count"]
        or sha256_file(fit_path) != selection["fit_receipt_sha256"]
        or any(selection["files"][name] != acquisition["files"][name] for name in (bank_name, csv_name))
        or fit["fit"]["checkpoint_sha256"] != acquisition["source_checkpoint_sha256"]
        or sha256_file(source / checkpoint) != fit["fit"]["checkpoint_sha256"]
        or fit["seed"] != seed or selection["seed"] != seed):
        raise ValueError(f"Invalid GPU row lineage at {source}")

    labeled, pool = (np.load(source / name, allow_pickle=False) for name in
                     ("labeled_indices.npy", "unlabeled_indices.npy"))
    split = formal_partition(seed)
    l0, u0 = (split.loc[split.role.eq(role), "canonical_index"].to_numpy() for role in ("l0", "u0"))
    ids = split.sort_values("canonical_index").sample_id.astype(str).to_numpy()
    if (not np.array_equal(labeled[:len(l0)], l0) or not np.array_equal(pool, u0[~np.isin(u0, labeled)])
        or len(np.unique(np.r_[labeled, pool])) != 3330
        or stable_hash(ids[labeled].tolist()) != acquisition["ordered_labeled_ids_hash"]
        or stable_hash(ids[pool].tolist()) != acquisition["ordered_pool_ids_hash"]):
        raise ValueError(f"Formal ordered L/U differs at {source}")
    actual = pd.read_csv(source / csv_name, usecols=["canonical_index", "sample_id"], dtype={"sample_id": str})
    if (actual.sample_id.tolist() != selection["outgoing_ids"]
        or actual.sample_id.tolist() != ids[actual.canonical_index.to_numpy()].tolist()
        or stable_hash(actual.sample_id.tolist()) != acquisition["selected_ids_ordered_hash"]):
        raise ValueError(f"Published selections differ at {source}")
    model = load_predictor_checkpoint(source / checkpoint)
    state = state_dict_hash(model)
    if state != fit["fit"]["checkpoint_state_hash"] or state != acquisition["source_checkpoint_state_hash"]:
        raise ValueError(f"Weight tensors differ from the archived state at {source}")
    saved = torch.load(source / checkpoint, map_location="cpu", weights_only=False)
    scales = np.asarray([saved["preprocessing"]["target_scales"][e] for e in ("V1", "V2")])
    scaled = np.load(source / bank_name, allow_pickle=False)
    raw = (scaled * scales[None, :, None]).astype(np.float32)
    if scaled.tobytes() != (raw / scales[None, :, None]).tobytes():
        raise ValueError(f"Inexact original-scale reconstruction of GPU bank at {source}")
    identity = {"checkpoint_sha256": sha256_file(source / checkpoint), "checkpoint_state_sha256": state,
                "source_selection_sha256": sha256_file(selection_path), "source_fit_sha256": sha256_file(fit_path),
                "normalized_gpu_npy_sha256": sha256_file(source / bank_name), "archive_backend": audit["gradient_backend"],
                "archived_gpu_bank_seconds": audit["gradient_bank_seconds"],
                "archived_gpu_bank_cache_reused": audit["gradient_cache_reused"]}
    return model, labeled, pool, (l0, u0, ids), actual.canonical_index.tolist(), scales, raw, scaled, identity


def compare_methods(gpu, cpu, labeled, pool, u0, planned, matrices):
    results = {}
    for method in ("R0", "R1", "R2", "R3", "Fixed-U0"):
        options = ({"fixed_reference": u0} if method == "Fixed-U0" else
                   {"observation_noise": np.asarray(matrices[method])})
        oracle, candidate = (select_gradient_ivr(bank, labeled, pool, **options) for bank in (gpu, cpu))
        g, c = (run["selected_canonical_indices"] for run in (oracle, candidate))
        if method == "R0" and g != planned:
            raise ValueError("Original archived GPU bank did not replay its R0 batch")
        scores_a, scores_b = oracle["initial_scores"], candidate["initial_scores"]
        results[method] = {"ordered_b32_equal": g == c, "overlap": len(set(g) & set(c)),
                           "first_different_step": next((i for i, (x, y) in enumerate(zip(g, c), 1) if x != y), None),
                           "spearman": float(spearmanr(scores_a, scores_b).statistic),
                           "score_relative_l2": relative(scores_b, scores_a),
                           "gpu_initial_risk": oracle["audit"]["initial_risk"], "gpu_final_risk": oracle["audit"]["final_risk"],
                           "gpu_ordered_batch": g, "cpu_ordered_batch": c}
    return results


def compare(args, seed):
    source = args.v3_rounds / f"gradient_ivr32-{seed}" / f"round_{args.round_index:02d}"
    model, labeled, pool, (l0, u0, ids), planned, scales, raw_gpu, norm_gpu, identity = load_origin(source, seed)
    graphs = args.graphs_root / f"seed_{seed}/scrubbed_graphs.pt"
    atom, angle = torch.load(graphs, map_location="cpu", weights_only=False)
    if any(torch.count_nonzero(g.y) for g in atom if g.y is not None):
        raise ValueError("Only the existing zero-target graph artifact is supported")
    receipt = args.crossfit_root / f"seed_{seed}/L333/compound/crossfit_receipt.json"
    calibration = read(receipt)
    if (calibration["rows"] != len(l0) or calibration["scheme"] != "compound" or calibration["test_truth_access_count"]
        or calibration["labeled_ids_hash"] != ids_hash(ids[l0]) or calibration["official_validation_fit_or_tuning_rows"]):
        raise ValueError("Frozen L333 compound noise matrices do not match the initial support")
    rows = np.r_[labeled, pool]
    config = CONFIG["acquisition"]["gradient"]
    key = config["sketch_dimension"], seed + config["projection_seed_offset"]
    started = perf_counter()
    raw_cpu = extract_bank(model, zip(*loader_pair(atom, angle, rows, 1)), rows, maps=(key,))[key]
    wall = perf_counter() - started
    norm_cpu = raw_cpu / scales[None, :, None]
    return {**identity, "seed": seed, "source_budget": len(labeled), "round": args.round_index, "rows": len(rows),
            "raw_gpu_buffer_sha256": sha256(raw_gpu.tobytes()).hexdigest(),
            "raw_cpu_buffer_sha256": sha256(raw_cpu.tobytes()).hexdigest(), "scales": scales.tolist(),
            "graph_file_sha256": sha256_file(graphs), "matrix_calibration_L333_sha256": sha256_file(receipt),
            "cpu_row_seconds": wall, "raw": errors(raw_cpu, raw_gpu), "normalized": errors(norm_cpu, norm_gpu),
            "methods": compare_methods(norm_gpu, norm_cpu, labeled, pool, u0, planned, calibration["noise"]),
            "label_reads": 0, "new_fits": 0, "torch_cpu_version": str(torch.__version__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-rounds", required=True, type=Path)
    parser.add_argument("--graphs-root", required=True, type=Path)
    parser.add_argument("--crossfit-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=(157, 887))
    parser.add_argument("--round-index", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(2):
        torch.set_num_threads(2)
        for seed in args.seeds:
            path = args.output / f"cpu_gpu_v3_{seed}_L{333 + 32 * args.round_index}.json"
            if path.exists():
                raise ValueError(f"Use a fresh receipt output at {path}")
            result = compare(args, seed)
            atomic_json(path, result)
            print(f"CPU / GPU: seed {seed} L{result['source_budget']}, raw byte equality {result['raw']['byte_equal']}")


if __name__ == "__main__":
    main()
