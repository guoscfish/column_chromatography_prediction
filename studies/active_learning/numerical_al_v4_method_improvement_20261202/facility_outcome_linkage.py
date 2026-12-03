"""Relate realized mean-coverage gains to validation gains only after V4 phase seal."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file

from ..numerical_al_v3_long_horizon_20261129.phase_integrity import checked_array
from .history import formal_partition, require, verify
from .supplement_phase_review import BATCH, SEEDS, csv_rows, phase_status, sealed_paths

ARMS = {("A", "common"): "core_set", ("B", "core_set32"): "core_set",
        ("B", "gradient_ivr32"): "current_ivr"}


def read(path):
    return json.loads(path.read_text())


def measure(route, rounds, ids):
    values, supports = [], []
    for row in rounds:
        budget = int(row["budget"])
        index = (budget - 333) // BATCH
        folder = route / f"round_{index:02d}"
        path = folder / "fit_receipt.json"
        verify(path, row["fit_receipt_sha256"])
        fit = read(path)
        labeled, pool = [checked_array(folder, fit, name)
                         for name in ("labeled_indices", "unlabeled_indices")]
        require(len(labeled) == budget
                and fit["test_truth_access_count"] == 0
                and fit["fit"]["checkpoint_sha256"] == row["checkpoint_sha256"]
                and stable_hash(ids[labeled].tolist()) == fit["labeled_ids_hash"]
                and stable_hash(ids[pool].tolist()) == fit["pool_ids_hash"],
                f"{folder}: inaccurate acquisition state")
        supports.append((labeled, pool))
        values.append((row, folder, fit))
    for (row, folder, fit), (after_row, _, after_fit), (labeled, pool), (next_l, next_u) in zip(
            values[:-1], values[1:], supports[:-1], supports[1:], strict=True):
        select_path = folder / "selection_receipt.json"
        decision = read(select_path)
        require(decision["fit_receipt_sha256"] == row["fit_receipt_sha256"]
                and stable_hash(decision["outgoing_ids"]) == decision["acquisition_contract"]["selected_ids_ordered_hash"],
                f"{folder}: acquisition source or ordered B32 mismatch")
        positions = {sample_id: i for i, sample_id in enumerate(ids[pool])}
        chosen = np.array([positions[sample_id] for sample_id in decision["outgoing_ids"]])
        require(len(chosen) == len(set(chosen)) == BATCH
                and np.array_equal(next_l, np.r_[labeled, pool[chosen]])
                and np.array_equal(next_u, np.delete(pool, chosen)),
                f"{folder}: B32 and next-round L/U ordering differs")
        latent = checked_array(folder, fit, "latent")
        known, candidates = latent[:len(labeled)], latent[len(labeled):]
        before = cdist(candidates, known, "sqeuclidean").min(axis=1)
        after = np.minimum(before, cdist(candidates, candidates[chosen], "sqeuclidean").min(axis=1))
        gains = {f"validation_gain_{metric}": fit["validation"][metric] - after_fit["validation"][metric]
                 for metric in ("combined_normalized_rmse", "V1_rmse", "V2_rmse")}
        yield {"budget": int(row["budget"]), "source_checkpoint_sha256": row["checkpoint_sha256"],
               "latent_sha256": fit["files"]["latent.npy"], "selection_receipt_sha256": sha256_file(select_path),
               "start_nrmse": fit["validation"]["combined_normalized_rmse"],
               "relative_coverage_gain": float(1 - after.mean() / before.mean()) if before.mean() else 0.0,
               **gains}


def run_linkage(run, analysis):
    round_rows = csv_rows(analysis / "per_round.csv")
    phases = {phase: phase_status(run, phase) for phase in ("A", "B")}
    output = []
    for (phase, origin), control in ARMS.items():
        status, contract, seal = phases[phase]
        if not status.get("completion_verified"):
            continue
        paths = sealed_paths(run, phase, contract, seal, round_rows)
        for seed in SEEDS:
            ids = formal_partition(seed).sample_id.to_numpy()
            branches = [paths[(origin, arm, seed)] for arm in ("facility_fixed", control)]
            require(branches[0][0]["source_binding"] == branches[1][0]["source_binding"],
                    f"Phase {phase}/{origin}/{seed}: paired source differs")
            metrics = [measure(run / f"phase_{phase}" / "rounds" / f"{origin}-{arm}-{seed}", rows, ids)
                       for arm, rows in zip(("facility_fixed", control), branches, strict=True)]
            for i, (fl, comparison) in enumerate(zip(*metrics, strict=True)):
                require(fl["budget"] == comparison["budget"]
                        and (i > 0 or fl["latent_sha256"] == comparison["latent_sha256"]),
                        f"Phase {phase}/{origin}/{seed}: budgets or same-state latent differ")
                output.append({"phase": phase, "origin": origin, "seed": seed, "control": control,
                               "gpu_uuid": contract["physical_gpu_uuid"], "budget": fl["budget"],
                               "same_state_at_anchor": i == 0,
                               **{f"facility_{k}": v for k, v in fl.items() if k != "budget"},
                               **{f"control_{k}": v for k, v in comparison.items() if k != "budget"},
                               "delta_coverage_gain": fl["relative_coverage_gain"] - comparison["relative_coverage_gain"],
                               "delta_nrmse_gain": fl["validation_gain_combined_normalized_rmse"]
                               - comparison["validation_gain_combined_normalized_rmse"]})
    return output, {phase: receipt for phase, (receipt, _, _) in phases.items()}


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-snapshot", type=Path, required=True, help="local copy including sealed latent and L/U arrays")
    parser.add_argument("--analysis", type=Path, required=True, help="published paired development metrics")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        rows, phases = run_linkage(args.run_snapshot, args.analysis)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    if rows:
        table = pd.DataFrame(rows)
        table.to_csv(args.output / "round_geometry_outcomes.csv", index=False)
        for (phase, origin), part in table.groupby(["phase", "origin"]):
            seed_means = part.groupby("seed")[["delta_coverage_gain", "delta_nrmse_gain"]].mean()
            x, y = seed_means.to_numpy().T
            summary.append({"phase": phase, "origin": origin, "seed_units": len(seed_means),
                            "paired_acquisition_steps": len(part),
                            "state_scope": "first selection same-state, later selections on paired own states",
                            "both_gains_positive_seeds": int(np.sum((x > 0) & (y > 0))),
                            "descriptive_seed_spearman": float(spearmanr(x, y).statistic)
                            if len(seed_means) >= 3 and np.ptp(x) and np.ptp(y) else None})
    result = {"phase_status": phases, "summaries": summary, "completed_round_rows": len(rows),
              "cpu_wall_seconds": perf_counter() - started, "gpu_fits": 0, "paid_api_calls": 0,
              "raw_label_reads": 0, "selector_recomputations": 0}
    (args.output / "outcome_linkage_receipt.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
