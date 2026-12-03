"""Reproduce CPU selector timings at the five frozen 4g state dimensions."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from src.qgeognn_al.active_learning_v2.coverage import coreset_tp_select
from .facility import _latent_distances, select_latent_facility


def naive_facility(reference_to_labeled, reference_to_candidates, batch_size):
    """Recompute the candidate-specific mean cost individually at every step."""
    nearest = reference_to_labeled.min(axis=1)
    available = list(range(reference_to_candidates.shape[1]))
    candidate_distances = np.ascontiguousarray(reference_to_candidates.T)
    positions = []
    for _ in range(batch_size):
        next_costs = [np.minimum(nearest, candidate_distances[point]).mean() for point in available]
        point = available.pop(int(np.argmin(next_costs)))
        nearest = np.minimum(nearest, candidate_distances[point])
        positions.append(point)
    return positions


def benchmark():
    seed = 20261202
    initial_labels, total_rows, width, batch_size = 333, 3330, 128, 32
    budgets = (333, 525, 813, 1005, 1229)
    latent = np.random.default_rng(seed).normal(size=(total_rows, width)).astype(np.float32)
    rows = []
    for n_labeled in budgets:
        started = perf_counter()
        coreset_tp_select(latent[n_labeled:], latent[:n_labeled], batch_size)
        core_set_seconds = perf_counter() - started
        for method, reference_start in (("Latent-FL-U", n_labeled), ("Latent-FL-Fixed", initial_labels)):
            reference = np.arange(reference_start, total_rows)
            labeled, pool = np.arange(n_labeled), np.arange(n_labeled, total_rows)
            result = select_latent_facility(latent, labeled, pool, batch_size, reference)
            to_labeled, to_candidates = _latent_distances(latent, n_labeled, reference)
            started = perf_counter()
            naive_positions = naive_facility(to_labeled, to_candidates, batch_size)
            naive_seconds = perf_counter() - started
            if result.selected_pool_positions.tolist() != naive_positions:
                raise RuntimeError(f"optimized selection differs at {method} L{n_labeled}")
            rows.append({
                "budget": n_labeled,
                "method": method,
                "candidate_rows": total_rows - n_labeled,
                "reference_rows": total_rows - reference_start,
                "computed_reference_rows": result.audit["computed_reference_rows"],
                "distance_matrix_bytes": result.audit["distance_matrix_bytes"],
                "gain_workspace_bytes": result.audit["gain_workspace_bytes"],
                "distance_seconds": result.audit["distance_wall_seconds"],
                "greedy_seconds": result.audit["greedy_wall_seconds"],
                "naive_greedy_seconds": naive_seconds,
                "v3_coreset_total_seconds": core_set_seconds,
                "naive_b32_exact_order_match": True,
            })
    return {
        "purpose": "CPU-only timing using synthetic latent values at 4g dimensions",
        "seed": seed,
        "batch_size": batch_size,
        "outer_train_rows": total_rows,
        "latent_dimension": width,
        "latent_bank_dtype": str(latent.dtype),
        "latent_bank_bytes": latent.nbytes,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "thread_settings": {name: os.environ.get(name) for name in (
            "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        "checkpoint_extractions": 0,
        "model_fits": 0,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(benchmark(), indent=2) + "\n", encoding="utf-8")
