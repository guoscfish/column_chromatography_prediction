"""Evaluate FL and Core-set on archived PureLLM states, with development-only response checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from src.qgeognn_al.active_learning_v2 import coverage, runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA, SOURCE_GRAPH_CACHE

from ..numerical_al_v2_20261127.audit_purellm import validation_response
from ..numerical_al_v2_20261127.states import PREREG, load_model
from .facility import select_latent_facility
from .history import BUDGETS, PURE, SEEDS, STUDY, V3, latent_values, features, formal_partition, read_json, require, verify
from .purellm_replay import archived_checkpoints


def replay_seed(context, metadata, history, checkpoints, original_curves):
    l0, u0, validation = (context.roles[role] for role in ("l0", "u0", "validation"))
    labeled, pool = l0, u0
    index = dict(zip(context.ids(np.r_[l0, u0]), np.r_[l0, u0], strict=True))
    geometry, responses = [], []
    for budget in BUDGETS:
        file, provenance = checkpoints[budget]
        l_hash, u_hash = (stable_hash(context.ids(rows)) for rows in (labeled, pool))
        if budget != 333:
            require((l_hash, u_hash) == (provenance.fit_l_order_sha256, provenance.fit_u_order_sha256),
                    f"{context.seed}/{budget}: replay ordered state disagrees with archived checkpoint")
        model = load_model(file, provenance.checkpoint_state_sha256).cpu()
        identity = {"seed": context.seed, "active_labels": budget,
                    "checkpoint_sha256": provenance.checkpoint_sha256,
                    "ordered_L_sha256": l_hash, "ordered_U_sha256": u_hash}
        started = perf_counter()
        predictions, order = runner.predict_outputs(model, context.atom, context.angle, validation, batch_size=128)
        require(np.array_equal(order, validation), f"{context.seed}/{budget}: validation IDs or order changed")
        q50 = predictions[:, [1, 4]]
        rmse_cpu = np.sqrt(((q50 - context.validation_truth) ** 2).mean(0))
        curve = original_curves.loc[(context.seed, budget)]
        rmse_archive = np.array([curve.validation_rmse_v1, curve.validation_rmse_v2])
        tolerance_ml = max(1e-3, 1e-4 * float(rmse_archive.max()))
        require(np.max(np.abs(rmse_cpu - rmse_archive)) <= tolerance_ml,
                f"{context.seed}/{budget}: CPU inference disagrees with archived validation RMSE")
        elapsed = perf_counter() - started
        responses.extend(
            {**identity, "source": "archived PureLLM checkpoint; CPU validation inference",
             "validation_inference_seconds": elapsed, "max_abs_rmse_vs_archive_ml": float(np.max(np.abs(rmse_cpu - rmse_archive))),
             **row}
            for row in validation_response(metadata, validation, context.validation_truth, q50)
        )
        if budget == BUDGETS[-1]:
            continue

        record = history.loc[(context.seed, budget)]
        actual_ids = json.loads(record.ordered_ids)
        require(provenance.checkpoint_sha256 == record.source_checkpoint_sha256
                and stable_hash(actual_ids) == record.ordered_ids_sha256, f"{context.seed}/{budget}: batch mismatch")
        pool_index = dict(zip(pool, range(len(pool)), strict=True))
        actual = np.fromiter((pool_index[index[sample]] for sample in actual_ids), dtype=np.int64)
        require(len(actual) == len(np.unique(actual)) == 32, "invalid realized B32")
        started = perf_counter()
        latent = coverage.extract_representations(model, context.atom, context.angle, np.r_[labeled, pool],
                                                  batch_size=128)
        latent_seconds = perf_counter() - started
        started = perf_counter()
        fl = select_latent_facility(latent, labeled, pool, 32, reference_indices=u0)
        core = coverage.coreset_tp_select(latent[len(labeled):], latent[:len(labeled)], 32)
        selection_seconds = perf_counter() - started
        percentile = rankdata(fl.initial_scores) / len(pool)
        metrics = latent_values(latent[:budget], latent[budget:], actual)
        fixed_scale = len(pool) / len(u0)
        actual_gain = metrics["latent_mean_nearest_labeled"] * metrics["latent_mean_reduction_fraction"] * fixed_scale
        fl_gain = fl.audit["coverage_cost_before"] - fl.audit["coverage_cost_after"]
        row = {
            **identity, "reference": "ordered fixed U0, uniform weights", "reference_rows": len(u0),
            "ordered_reference_sha256": stable_hash(context.ids(u0)), "realized_B32_sha256": record.ordered_ids_sha256,
            "actual_fl_singleton_percentile": float(percentile[actual].mean()),
            "fl_singleton_percentile": float(percentile[fl.selected_pool_positions].mean()),
            "core_singleton_percentile_on_fl_objective": float(percentile[core].mean()),
            "actual_fl_fixed_gain_sq": actual_gain, "greedy_fl_fixed_gain_sq": fl_gain,
            "actual_to_fl_gain_ratio": actual_gain / fl_gain if fl_gain > 0 else np.nan,
            "latent_inference_seconds": latent_seconds, "cpu_selection_seconds": selection_seconds,
        }
        for name, positions in (("fl", fl.selected_pool_positions), ("core", core)):
            overlap = len(set(actual).intersection(positions))
            row[f"actual_to_{name}_overlap"] = overlap
            row[f"actual_to_{name}_jaccard"] = overlap / (64 - overlap)
            row[f"{name}_ordered_ids"] = json.dumps(context.ids(pool[positions]), separators=(",", ":"))
            row[f"{name}_latent_avg_reduction"] = latent_values(latent[:budget], latent[budget:], positions)[
                "latent_mean_reduction_fraction"]
        geometry.append(row)
        labeled = np.r_[labeled, pool[actual]]
        pool = np.delete(pool, actual)
    return geometry, responses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    args = parser.parse_args()
    frozen = read_json(V3 / "FROZEN_CONFIG.json")
    verify(SOURCE_GRAPH_CACHE, frozen["graph_cache_sha256"])
    verify(SOURCE_DATA, frozen["source_data_sha256"])
    behavior = STUDY / "behavior"
    receipt = read_json(behavior / "receipt.json")
    for name in ("accepted_batch_ids.csv", "purellm_fit_provenance.csv"):
        verify(behavior / name, receipt["artifacts_sha256"][name])
    file_hashes = {part.strip("*"): digest for digest, part in
                   (line.split(maxsplit=1) for line in (args.archive / "SHA256SUMS").read_text().splitlines())}
    verify(args.archive / "learning_curves.csv", file_hashes["learning_curves.csv"])
    original_curves = pd.read_csv(args.archive / "learning_curves.csv").set_index(["seed", "active_labels"])
    accepted = pd.read_csv(behavior / "accepted_batch_ids.csv").query("method == @PURE")
    accepted = accepted.set_index(["seed", "active_labels"], verify_integrity=True)
    fit_provenance = pd.read_csv(behavior / "purellm_fit_provenance.csv")
    metadata = features()
    args.scratch.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        started = perf_counter()
        with TemporaryDirectory(prefix=f"purellm-longitudinal-{seed}-", dir=args.scratch) as directory:
            context = seq.SequentialSeedContext(seed, formal_partition(seed), args.scratch / f"context_{seed}", PREREG)
            checkpoints = archived_checkpoints(args.archive, fit_provenance, seed, BUDGETS, directory)
            geometry, responses = replay_seed(context, metadata, accepted, checkpoints, original_curves)
        result = {}
        for table, name in ((geometry, "same_state"), (responses, "validation_local_response")):
            file = args.out / f"{name}_{seed}.csv"
            pd.DataFrame(table).to_csv(file, index=False)
            result[file.name] = sha256_file(file)
        receipt = {"seed": seed, "checkpoint_loads": len(checkpoints), "latent_states": len(geometry),
                   "development_prediction_states": len(checkpoints), "selector_replays": len(geometry) * 2,
                   "original_test_truth_accesses": 0, "hidden_candidate_truth_accesses": 0, "gpu_fits": 0,
                   "paid_api_calls": 0, "wall_seconds": perf_counter() - started,
                   "latent_seconds": sum(r["latent_inference_seconds"] for r in geometry),
                   "selection_seconds": sum(r["cpu_selection_seconds"] for r in geometry),
                   "development_inference_seconds": sum(
                       r["validation_inference_seconds"] for r in {r["active_labels"]: r for r in responses}.values()),
                   "artifacts_sha256": result}
        (args.out / f"replay_receipt_{seed}.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"{seed}: {len(geometry)} frozen replays and {len(checkpoints)} validation states", flush=True)


if __name__ == "__main__":
    main()
