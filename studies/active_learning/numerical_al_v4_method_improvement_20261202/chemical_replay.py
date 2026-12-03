"""Replay V3's model-independent Fixed Chemical32 control on sealed states."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from rdkit import rdBase

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v2_20261127.numerical_selectors import joint_coverage_select
from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from ..numerical_al_v3_long_horizon_20261129.fixed_chemical import fixed_chemical_matrix, read_chemical_metadata
from .facility import _reference_rows, _uniform_facility

STUDY = Path(__file__).resolve().parent
V3 = STUDY.parent / "numerical_al_v3_long_horizon_20261129"
REPORT = V3 / "reports/sealed_L1485"


def replay(seeds, budgets):
    receipt = json.loads((REPORT / "report_receipt.json").read_text())
    historical_config = json.loads((V3 / "FROZEN_CONFIG.json").read_text())
    source_hash = sha256_file(SOURCE_DATA)
    batches_path = REPORT / "batches.csv"
    batches_hash = sha256_file(batches_path)
    if (receipt["status"] != "PASS" or receipt["test_truth_access_count"]
            or batches_hash != receipt["artifacts_sha256"]["batches.csv"]
            or source_hash != historical_config["source_data_sha256"]):
        raise RuntimeError("V3 metadata or ordered batch history failed its reported digest")
    frame = read_chemical_metadata(SOURCE_DATA)
    rows = pd.read_csv(batches_path)
    rows = rows[rows.method.eq("fixed_chemical32")].sort_values(["seed", "active_labels"])
    ids = frame.sample_id.to_numpy()
    by_id = {sample_id: index for index, sample_id in enumerate(ids)}

    records = []
    for seed in seeds:
        partition = formal_partition(seed)
        if partition.sample_id.tolist() != ids.tolist():
            raise RuntimeError(f"seed {seed} partition and canonical data order differ")
        labeled, pool = (partition.loc[partition.role.eq(role), "canonical_index"].to_numpy(int)
                         for role in ("l0", "u0"))
        fixed = pool.copy()
        seed_rows = rows[rows.seed.eq(seed)]
        if seed_rows.active_labels.tolist() != list(range(333, 1485, 32)):
            raise RuntimeError(f"seed {seed} lacks a complete ordered V3 chemical trajectory")
        for row in seed_rows.itertuples(index=False):
            picked_ids = json.loads(row.outgoing_ids)
            picked = np.asarray([by_id[identity] for identity in picked_ids])
            if (len(labeled) != row.active_labels or len(picked) != 32 or len(set(picked)) != 32
                    or not np.isin(picked, pool).all()):
                raise RuntimeError(f"seed {seed} L{row.active_labels} violates the historical ID transition")
            if row.active_labels in budgets:
                started = perf_counter()
                distance = fixed_chemical_matrix(frame, labeled, pool)
                distance_seconds = perf_counter() - started
                n_labeled = len(labeled)
                positions = joint_coverage_select(distance, n_labeled, 32)
                replayed = pool[positions]
                _, reference_rows = _reference_rows(labeled, pool, fixed)
                facility = _uniform_facility(
                    lambda refs: (distance[refs, :n_labeled], distance[refs, n_labeled:]),
                    n_labeled, reference_rows, 32,
                )
                initial_radii = distance[reference_rows, :n_labeled].min(axis=1)
                core_radii = np.minimum(initial_radii, distance[np.ix_(reference_rows, n_labeled + positions)].min(axis=1))
                records.append({
                    "seed": seed, "budget": row.active_labels,
                    "ordered_labeled_ids_hash": stable_hash(ids[labeled].tolist()),
                    "ordered_pool_ids_hash": stable_hash(ids[pool].tolist()),
                    "archived_selection_receipt_sha256": row.selection_receipt_sha256,
                    "archived_ordered_batch_hash": stable_hash(picked_ids),
                    "replayed_ordered_batch_hash": stable_hash(ids[replayed].tolist()),
                    "exact_order_match": bool(np.array_equal(replayed, picked)),
                    "replayed_overlap": len(set(replayed) & set(picked)),
                    "facility_overlap_with_coreset": len(set(facility.selected_pool_positions) & set(positions)),
                    "fixed_chemical_reference_mean_before": float(initial_radii.mean()),
                    "fixed_chemical_reference_mean_coreset": float(core_radii.mean()),
                    "fixed_chemical_reference_mean_facility": float(facility.nearest_after.mean()),
                    "fixed_chemical_reference_max_coreset": float(core_radii.max()),
                    "fixed_chemical_reference_max_facility": float(facility.nearest_after.max()),
                    "distance_matrix_bytes": distance.nbytes,
                    "distance_seconds": distance_seconds,
                    "facility_greedy_seconds": facility.audit["greedy_wall_seconds"],
                })
            labeled = np.r_[labeled, picked]
            pool = pool[~np.isin(pool, picked)]
    exact = sum(record["exact_order_match"] for record in records)
    if len(records) != len(seeds) * len(budgets):
        raise RuntimeError("replay did not cover the requested states")
    return {
        "study": "V3 Fixed Chemical32 ordered B32 replay and pure-chemical facility counterfactual",
        "source_data_sha256": source_hash, "published_batches_sha256": batches_hash,
        "numpy": np.__version__, "rdkit": rdBase.rdkitVersion, "records": records,
        "exact_order_matches": exact, "states": len(records), "model_fits": 0,
        "new_label_reveals": 0, "test_truth_access_count": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--full-trajectory", action="store_true")
    args = parser.parse_args()
    config = json.loads((STUDY / "FROZEN_CONFIG.json").read_text())
    budgets = list(range(333, 1485, 32)) if args.full_trajectory else config["frozen_budgets"]
    atomic_json(args.output, replay(config["seeds"], budgets))
