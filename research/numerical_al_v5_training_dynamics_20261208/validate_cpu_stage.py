"""Compare a CPU chunk gradient bank with the completed GPU row oracle for one stage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import spearmanr
import torch
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import loader_pair
from studies.active_learning.numerical_al_v2_20261127.gradients import extract_bank
from studies.active_learning.numerical_al_v2_20261127.states import load_model
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr


def read(path):
    return json.loads(path.read_text())


def verify_file(path, digest):
    if sha256_file(path) != digest:
        raise RuntimeError(f"Provenance mismatch for {path}")


def select(bank, labeled, pool):
    answer = select_gradient_ivr(bank, labeled, pool)
    return answer["initial_scores"], answer["selected_canonical_indices"], answer["audit"]["final_risk"]


def compare(args):
    work = args.run / "seed_157/L333/replay/trajectory"
    entry = read(work / "capture.json")["epochs"]["10"]
    checkpoint = work / "epoch_10.pt"
    verify_file(checkpoint, entry["sha256"])
    context = args.run / "contexts/157"
    graph = context / "scrubbed_graphs.pt"
    graph_receipt = read(graph.with_suffix(".pt.contract.json"))
    verify_file(graph, graph_receipt["sha256"])
    partition = seq._partition(157)
    labeled = partition.loc[partition.role.eq("l0"), "canonical_index"].to_numpy()
    pool = partition.loc[partition.role.eq("u0"), "canonical_index"].to_numpy()
    rows = np.r_[labeled, pool]
    binding = stable_hash(partition.sample_id.iloc[rows].tolist())
    if len(labeled) != 333 or len(pool) != 2997 or len(np.unique(rows)) != 3330:
        raise RuntimeError("Canonical L333 partition mismatch")

    args.output.mkdir(exist_ok=False)
    atom, angle = torch.load(graph, map_location="cpu", weights_only=False)
    if any(torch.count_nonzero(item.y) for item in atom):
        raise RuntimeError("Graph data do not have zero-sentinel labels")
    model = load_model(checkpoint, entry["state_sha256"])
    if next(model.parameters()).device.type != "cpu":
        raise RuntimeError("CPU-only qualification received a non-CPU model")
    key = (128, 4000037 + 157)
    engine = "row" if args.cpu_forward_rows == 1 else "chunk"
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(2):
        started = time.perf_counter()
        bank = extract_bank(model, zip(*loader_pair(atom, angle, rows, args.cpu_forward_rows), strict=True),
                            rows, maps=[key], engine=engine)[key]
        elapsed = time.perf_counter() - started
    cpu_path = args.output / f"cpu_{engine}_epoch10_128.npy"
    np.save(cpu_path, bank, allow_pickle=False)
    print(f"CPU_BANK_SEALED seconds={elapsed:.3f} sha256={sha256_file(cpu_path)}", flush=True)

    wait_until = time.monotonic() + args.wait_seconds
    oracle_receipt_path = None
    while oracle_receipt_path is None:
        for path in (args.run / "gradient_cache").glob("*.json"):
            candidate = read(path)
            ident = candidate["input"]
            if (ident["checkpoint_sha256"] == entry["sha256"] and ident["mapping"] == list(key)
                    and ident["ordered_ids_hash"] == binding and candidate["backend"]["engine"] == "row"):
                oracle_receipt_path = path
                break
        if oracle_receipt_path is None:
            if time.monotonic() >= wait_until:
                raise TimeoutError("GPU row-oracle bank is not sealed")
            time.sleep(5)
    oracle_path = oracle_receipt_path.with_suffix(".npy")
    verify_file(oracle_path, read(oracle_receipt_path)["matrix_sha256"])
    oracle = np.load(oracle_path, allow_pickle=False)
    scale = np.array([graph_receipt["contract"]["preprocessing"]["target_scales"][f"V{i}"] for i in (1, 2)])
    with threadpool_limits(2):
        cpu_bank, gpu_bank = bank / scale[None, :, None], oracle / scale[None, :, None]
        cpu_scores, cpu_ids, cpu_risk = select(cpu_bank, labeled, pool)
        gpu_scores, gpu_ids, gpu_risk = select(gpu_bank, labeled, pool)
        pool_positions = {int(row): position for position, row in enumerate(pool)}
        cpu_on_gpu = select_gradient_ivr(gpu_bank, labeled, pool,
                                         selected_candidate_positions=[pool_positions[row] for row in cpu_ids])
        cpu_on_gpu_risk = cpu_on_gpu["audit"]["final_risk"]
        relative_error = float(np.linalg.norm(bank - oracle) / np.linalg.norm(oracle))
        singleton_relative_error = float(np.linalg.norm(cpu_scores - gpu_scores) / np.linalg.norm(gpu_scores))
    lock_sidecar = oracle_receipt_path.with_suffix(".lock")
    summary = {
        "source_run": str(args.run), "seed": 157, "budget": 333, "epoch": 10, "map": list(key),
        "ordered_ids_sha256": binding, "checkpoint_sha256": entry["sha256"], "graph_sha256": sha256_file(graph),
        "cpu_engine": engine, "cpu_forward_rows": args.cpu_forward_rows, "cpu_seconds": elapsed,
        "cpu_bank_sha256": sha256_file(cpu_path),
        "gpu_row_bank_sha256": sha256_file(oracle_path), "gpu_row_receipt_sha256": sha256_file(oracle_receipt_path),
        "gpu_row_approx_wall_seconds_lock_to_seal": oracle_receipt_path.stat().st_mtime - lock_sidecar.stat().st_mtime,
        "relative_frobenius_error": relative_error, "maximum_abs_sketch_error_ml": float(np.abs(bank - oracle).max()),
        "allclose_1e_minus_4": bool(np.allclose(bank, oracle, atol=1e-4, rtol=1e-4)),
        "singleton_spearman": float(spearmanr(cpu_scores, gpu_scores).statistic),
        "singleton_relative_l2_error": singleton_relative_error,
        "ordered_B32_identical": cpu_ids == gpu_ids, "B32_overlap": len(set(cpu_ids) & set(gpu_ids)),
        "cpu_B32": cpu_ids, "gpu_B32": gpu_ids, "cpu_final_risk": cpu_risk, "gpu_final_risk": gpu_risk,
        "cpu_B32_on_gpu_row_risk": cpu_on_gpu_risk,
        "new_fits": 0, "labels_read": 0, "torch_version": str(torch.__version__),
    }
    (args.output / "equivalence.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wait-seconds", type=int, default=480)
    parser.add_argument("--cpu-forward-rows", type=int, choices=(1, 4), default=4)
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
