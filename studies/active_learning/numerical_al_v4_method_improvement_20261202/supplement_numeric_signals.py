"""Profile archived QBC/IVR B32 within each numerical strategy's own pool."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .history import BUDGETS, SEEDS, V2_EARLY, V3_REPORT, read_json, read_v3, require, verify

V3_ARCHIVE = Path("numerical_al_v3_long_horizon_20261129/trajectories_a100/rounds")
V2_ARCHIVE = Path("numerical_al_v2_20261127/a100_sxm_42095/stage_a_same_card/windows")
SIGNALS = {"gradient_ivr32": "gradient_ivr_singleton", "hybrid": "qbc_k3"}
WINDOWS = ((333, 525), (525, 813), (813, 1005), (1005, 1485))
SCORES_PATH = "acquisition_artifacts/singleton_scores.csv"
CONTRACT_PATH = "acquisition_artifacts/contract.json"


def archived_scan(archive):
    curves, selections, _ = read_v3()
    results = []
    for method, signal in SIGNALS.items():
        for seed in SEEDS:
            route = f"{method}-{seed}"
            for index, budget in enumerate(BUDGETS[:-1]):
                first, last = next((lo, hi) for lo, hi in WINDOWS if lo <= budget < hi)
                key = method, seed, budget
                registered = selections[key]
                route_path = Path(route) / f"round_{index:02d}"
                if index < 3:
                    location = archive / V2_ARCHIVE / route_path
                    receipt = registered["v2_record"]
                    receipt_sha = sha256_file(V2_EARLY / "windows" / route_path / "round_receipt.json")
                else:
                    location = archive / V3_ARCHIVE / route_path
                    receipt_path = location / "selection_receipt.json"
                    receipt_sha = registered["selection_receipt_sha256"]
                    verify(receipt_path, receipt_sha)
                    receipt = read_json(receipt_path)

                verify(location / CONTRACT_PATH, receipt["files"][CONTRACT_PATH])
                verify(location / SCORES_PATH, receipt["files"][SCORES_PATH])
                contract = read_json(location / CONTRACT_PATH)
                if index >= 3:
                    require(receipt["acquisition_contract"] == contract, f"{key}: embedded contract mismatch")
                chosen = receipt["outgoing_ids"]
                require(len(chosen) == len(set(chosen)) == 32
                        and stable_hash(chosen) == contract["selected_ids_ordered_hash"]
                        and contract["source_checkpoint_sha256"] == curves[key]["checkpoint_sha256"]
                        and (contract["method"], contract["outer_seed"], contract["source_round"])
                        == (method, seed, index)
                        and not receipt["test_truth_access_count"], f"{key}: bad selection binding")
                data = pd.read_csv(location / SCORES_PATH, dtype={"sample_id": str}, float_precision="round_trip")
                require(data.sample_id.is_unique and stable_hash(data.sample_id.tolist()) == contract["ordered_pool_ids_hash"]
                        and np.isfinite(data.singleton_score).all() and set(chosen) <= set(data.sample_id),
                        f"{key}: score pool does not match sealed ordered U")
                ranks = pd.Series(rankdata(data.singleton_score) / len(data), index=data.sample_id).loc[chosen].to_numpy()
                results.append({
                    "method": method, "signal": signal, "seed": seed, "active_labels": budget,
                    "stage_start": first, "stage_end": last, "pool_rows": len(data),
                    "selected_mean_percentile": ranks.mean(), "selected_median_percentile": np.median(ranks),
                    "selected_top_decile_count": np.count_nonzero(ranks > .9),
                    "selected_min_percentile": ranks.min(),
                    "ordered_u_sha256": contract["ordered_pool_ids_hash"],
                    "checkpoint_sha256": contract["source_checkpoint_sha256"],
                    "scores_sha256": receipt["files"][SCORES_PATH],
                    "selection_receipt_sha256": receipt_sha,
                })
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    table = archived_scan(args.archive)
    require(len(table) == len(SIGNALS) * len(SEEDS) * (len(BUDGETS) - 1), "incomplete numerical profiles")
    keys = ["method", "signal", "stage_start", "stage_end"]
    by_seed = table.groupby(keys + ["seed"], as_index=False).agg(
        batches=("active_labels", "size"), mean_selected_percentile=("selected_mean_percentile", "mean"),
        mean_top_decile_count=("selected_top_decile_count", "mean"),
    )
    by_stage = by_seed.groupby(keys, as_index=False).agg(
        seeds=("seed", "size"), batches=("batches", "sum"),
        seed_median_percentile=("mean_selected_percentile", "median"),
        seed_min_percentile=("mean_selected_percentile", "min"),
        seed_max_percentile=("mean_selected_percentile", "max"),
        seed_median_top_decile_count=("mean_top_decile_count", "median"),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {"numeric_own_state_signals.csv": table, "numeric_signals_seed_stage.csv": by_seed,
               "numeric_signals_stage.csv": by_stage}
    for name, df in outputs.items():
        df.to_csv(args.out / name, index=False)
    atomic_json(args.out / "numeric_signals_receipt.json", {
        "scope": "own-state selected percentiles: no cross-method same-state comparison",
        "batches": len(table), "raw_archived_bytes": sum(p.stat().st_size for p in args.archive.rglob("*.json"))
        + sum(p.stat().st_size for p in args.archive.rglob("*.csv")),
        "independent_units": "five trajectories per method, serial batches summarized within seed",
        "cpu_wall_seconds": perf_counter() - started,
        "v3_published_report_sha256": sha256_file(V3_REPORT / "report_receipt.json"),
        "outputs_sha256": {name: sha256_file(args.out / name) for name in outputs},
        "new_model_fits": 0, "new_inference": 0, "label_reads": 0,
        "test_truth_accesses": 0, "paid_api_calls": 0,
    })


if __name__ == "__main__":
    main()
