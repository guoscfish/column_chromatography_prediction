"""Audit per-round coverage and strict development responses from sealed arrays."""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA
from ..numerical_al_v2_20261127.audit_purellm import geometry_pairs, validation_response
from ..numerical_al_v2_20261127.summarize_local_response import features
from ..numerical_al_v3_long_horizon_20261129 import phase_integrity, run_v3
from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from ..numerical_al_v3_long_horizon_20261129.fixed_chemical import fixed_chemical_matrix


def radii(distance, count, picks):
    before = distance[:, :count].min(axis=1)
    after = np.minimum(before, distance[:, count:].min(axis=1)) if len(picks) else before
    return {"mean_radius": float(before.mean()), "max_radius": float(before.max()),
            "median_radius": float(np.median(before)), "mean_reduction": float((before - after).mean()),
            "max_reduction": float(before.max() - after.max())}


def vectors(design, count, picks):
    references = np.r_[np.arange(count), picks + count]
    return radii(cdist(design[count:], design[references], metric="sqeuclidean"), count, picks)


def run(figures, output):
    frame = features()

    @lru_cache(maxsize=5)
    def seed_geometry(seed):
        partition = formal_partition(seed)
        if frame.sample_id.tolist() != partition.sample_id.astype(str).tolist():
            raise RuntimeError("Geometry inputs have a different feature ordering")
        parts = [partition.loc[partition.role.eq(role), "canonical_index"].to_numpy(int)
                 for role in ("l0", "u0", "validation")]
        l0, u0, validation = parts
        position = {int(index): i for i, index in enumerate(np.r_[l0, u0])}
        truth = RestrictedLabelStore(SOURCE_DATA, partition).reveal(frame.iloc[validation].sample_id.tolist(),
                                                                 "initial_fit")
        return position, fixed_chemical_matrix(frame, l0, u0), validation, truth

    geometry, response, pairs = [], [], []
    for path in figures:
        receipt = seq._json(path)
        if receipt["test_truth_access_count"]:
            raise RuntimeError(f"Forbidden test truth access in {path}")
        identity = {key: receipt[key] for key in ("seed", "method", "round", "active_labels")}
        directory = path.parent
        position, chemical, val_rows, truth = seed_geometry(receipt["seed"])
        labeled, pool, valid, predicted, latent = [
            phase_integrity.checked_array(directory, receipt, name) for name in
            ("labeled_indices", "unlabeled_indices", "validation_indices", "validation_predictions", "latent")
        ]
        if not np.array_equal(val_rows, valid) or len(labeled) != receipt["active_labels"]:
            raise RuntimeError("Validation or labeled row order does not match the formal split")
        response.extend({**identity, **record} for record in validation_response(frame, valid, truth, predicted[:, (1, 4)]))
        path_choice = directory / "selection_receipt.json"
        picks = np.empty(0, dtype=int)
        if path_choice.is_file():
            choice = seq._json(path_choice)
            if choice["test_truth_access_count"] or choice["fit_receipt_sha256"] != sha256_file(path):
                raise RuntimeError("Coverage selection is detached from the source fit")
            picks = run_v3.b32_positions(choice["outgoing_ids"], frame.iloc[pool].sample_id.astype(str).tolist())
            pairs.extend({**identity, **record} for record in geometry_pairs(frame, labeled, pool[picks]))
            name = "acquisition_artifacts/gradient_bank.npy"
            if name in choice["files"]:
                if sha256_file(directory / name) != choice["files"][name]:
                    raise RuntimeError("Gradient coverage bank does not match the chosen batch")
                bank = np.load(directory / name, allow_pickle=False)
                geometry.append({**identity, "space": "gradient",
                                 **vectors(bank.reshape(len(bank), -1), len(labeled), picks)})
        references = np.r_[labeled, pool[picks]]
        distances = chemical[np.ix_([position[int(i)] for i in pool], [position[int(i)] for i in references])]
        geometry.append({**identity, "space": "chemical", **radii(distances, len(labeled), picks)})
        geometry.append({**identity, "space": "latent", **vectors(latent, len(labeled), picks)})
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("coverage", geometry), ("strict_validation_response", response), ("strict_batch_pairs", pairs)):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.rounds.glob("*/round_*/fit_receipt.json"))
    if not paths:
        parser.error("No sealed fit receipts found")
    with threadpool_limits(2):
        run(paths, args.output)


if __name__ == "__main__":
    main()
