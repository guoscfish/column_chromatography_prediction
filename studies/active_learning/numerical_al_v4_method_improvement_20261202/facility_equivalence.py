"""Check exact FL reference equivalence on all 50 frozen latent states."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from ..numerical_al_v3_long_horizon_20261129.phase_integrity import checked_array
from .facility import select_latent_facility
from .frozen import CONFIG, STUDY, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("v3", "receipts", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    results = []
    with threadpool_limits(limits=2):
        for seed in CONFIG["seeds"]:
            partition = formal_partition(seed)
            u0 = partition.loc[partition.role.eq("u0"), "canonical_index"].to_numpy()
            receipt = read(args.receipts / f"seed_{seed}.json")
            for state in receipt["states"]:
                budget, method = state["budget"], state["source_method"]
                index = (budget - CONFIG["initial_labels"]) // CONFIG["batch_size"]
                directory = (args.v3 / "rounds" / f"{method if index else 'fixed_chemical32'}-{seed}"
                             / f"round_{index:02d}")
                fit_path = directory / "fit_receipt.json"
                fit = read(fit_path)
                if fit["fit"]["checkpoint_sha256"] != state["checkpoint_sha256"]:
                    raise RuntimeError("facility replay checkpoint differs from the qualified state")
                labeled, pool, latent = (checked_array(directory, fit, name)
                                         for name in ("labeled_indices", "unlabeled_indices", "latent"))
                current = select_latent_facility(latent, labeled, pool, CONFIG["batch_size"])
                fixed = select_latent_facility(latent, labeled, pool, CONFIG["batch_size"], reference_indices=u0)
                factor = len(pool) / len(u0)
                if (not np.array_equal(current.selected_pool_positions, fixed.selected_pool_positions)
                        or not np.array_equal(current.initial_scores * factor, fixed.initial_scores)):
                    raise RuntimeError(f"FL reference equivalence failed, {method} seed {seed} L{budget}")
                results.append({
                    "seed": seed, "method": method, "budget": budget, "old_overlap_count": state["facility_batch_overlap"],
                    "ordered_B32_positions_sha256": stable_hash(current.selected_pool_positions.tolist()),
                    "score_scale_fixed_over_current": factor, "ordered_B32_identical": True,
                    "all_scaled_singleton_scores_exact": True, "fit_receipt_sha256": sha256_file(fit_path),
                })
    atomic_json(args.output, {
        "results": results, "states": len(results),
        "production_facility_sha256": sha256_file(STUDY / "facility.py"),
        "test_truth_access_count": 0, "new_fits": 0, "new_reveals": 0,
    })


if __name__ == "__main__":
    main()
