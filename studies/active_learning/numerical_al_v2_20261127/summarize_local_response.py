"""Audit strict one-factor validation response and sealed batch geometry by window."""

from __future__ import annotations

import argparse
from pathlib import Path

from scipy.stats import rankdata

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, ids_hash, stable_hash
from src.qgeognn_al.active_learning_v2.sequential_acquisition import validate_trajectory_transition
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA
from src.qgeognn_al.training.predictor import atomic_json

from .audit_purellm import FEATURE_COLUMNS, geometry_pairs, validation_response
from .run_cuda import verify_outgoing
from .states import CONFIG, STUDY
from .summarize_cuda_windows import read_window, window_receipts


def features():
    data = pd.read_csv(SOURCE_DATA, usecols=lambda col: col in FEATURE_COLUMNS, dtype={"sample_id": str})
    ratio = data["PE/EA"].str.split("/", expand=True).to_numpy(float)
    data["EA_fraction"] = ratio[:, 1] / ratio.sum(axis=1)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("A", "B"), required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True, help="freeze the stage's anchor predictions on CPU")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-stage-a-controls", action="store_true")
    args = parser.parse_args()
    if args.include_stage_a_controls and args.stage != "A":
        parser.error("Stage A controls are only supported for an all-new Stage A block")
    args.output.mkdir(parents=True, exist_ok=True)
    if sha256_file(SOURCE_DATA) != CONFIG["source_sha256"]:
        raise RuntimeError("canonical data does not match the frozen acquisition states")
    data = features()
    lookup = dict(zip(data.sample_id, range(len(data)), strict=True))
    setup = CONFIG[f"stage_{args.stage.lower()}"]
    methods = list(CONFIG["stage_a"]["methods"])
    if args.stage == "B":
        methods.extend(setup["comparators"])
    if args.include_stage_a_controls:
        methods.extend(("random", "hybrid", "cw_lcmd"))
    costs, responses, geometries, complete, sealed_rounds = {}, [], [], [], []
    verified_windows = {}
    with (args.output / "scope.txt").open("w") as scope:
        scope.write("Strict pair changes use already visible validation outcomes. Batch geometry consumes covariates only.\n")
    for method in methods:
        costs[method] = 0.0
        seen = []
        for seed in CONFIG["stage_a"]["seeds"]:
            window = read_window(args.run_root, args.stage, method, seed)
            if not window:
                continue
            partition = seq._partition(seed)
            validation = partition.loc[partition.role.eq("validation"), "canonical_index"].to_numpy(int)
            ids = data.iloc[validation].sample_id.tolist()
            store = RestrictedLabelStore(SOURCE_DATA, partition)
            truth = store.reveal(ids, "initial_fit")
            source_round = setup["source_round"]
            span = range(source_round, source_round + len(setup["budgets"]))
            anchor = args.capture / f"seed_{seed}_round_{source_round:02d}"
            meta = seq._json(anchor / "receipt.json")
            run = args.run_root / f"{method}-{seed}"
            contract = seq._json(run / "run_contract.json")
            if (meta["seed"] != seed or meta["source_round"] != source_round
                    or meta["source_checkpoint_sha256"] != contract["source_checkpoint_sha256"]
                    or meta["source_receipt_hash"] != contract["source_round_hash"]
                    or meta["test_truth_access_count"] != 0
                    or sha256_file(anchor / "arrays.npz") != meta["arrays_sha256"]):
                raise RuntimeError("frozen mechanism anchor does not match sequential branch")
            with np.load(anchor / "arrays.npz", allow_pickle=False) as arrays:
                if (not np.array_equal(validation, arrays["validation"])
                        or not np.array_equal(truth, arrays["validation_truth"])):
                    raise RuntimeError("validation identity or legal truth changed")
                labeled, pool = arrays["labeled"], arrays["pool"]
                initial = arrays["predictions"][0, len(pool):][:, [1, 4]]
            if (stable_hash(data.iloc[labeled].sample_id.tolist()) != meta["ordered_L_t_hash"]
                    or stable_hash(data.iloc[pool].sample_id.tolist()) != meta["ordered_U_t_hash"]):
                raise RuntimeError("captured canonical candidate order changed")
            previous = None
            for round_index, budget in zip(span, setup["budgets"], strict=True):
                directory = run / f"round_{round_index:02d}"
                receipt = seq._json(directory / "round_receipt.json")
                verify_outgoing(directory, receipt)
                labeled_ids = data.iloc[labeled].sample_id.tolist()
                pool_ids = data.iloc[pool].sample_id.tolist()
                if (receipt["labeled_ids_hash"] != ids_hash(labeled_ids)
                        or receipt["pool_ids_hash"] != ids_hash(pool_ids)):
                    raise RuntimeError("rebuilt labeled or candidate states differ from runtime")
                if round_index == source_round:
                    prediction = initial
                else:
                    table = pd.read_csv(directory / "model/predictions.csv.gz", dtype={"sample_id": str})
                    if table.sample_id.tolist() != ids:
                        raise RuntimeError("validation prediction order changed")
                    prediction = table[["V1_q50", "V2_q50"]].to_numpy()
                    costs[method] += receipt["fit"]["training_seconds"]
                if prediction.shape != truth.shape or not np.isfinite(prediction).all():
                    raise RuntimeError("validation q50 predictions are not finite aligned V1/V2 rows")
                responses.extend({"method": method, "seed": seed, "budget": budget, **row}
                                 for row in validation_response(data, validation, truth, prediction))
                current = {
                    "method": method, "seed": seed, "budget": budget,
                    "combined_normalized_rmse": receipt["validation"]["combined_normalized_rmse"],
                    "main_fit_seconds": receipt["fit"].get("training_seconds", 0.0) if round_index != source_round else 0.0,
                    "auxiliary_fit_seconds": sum(
                        f["training_seconds"] for f in receipt["auxiliary_fits"] if not f["reused"]),
                    "auxiliary_new_fits": sum(not f["reused"] for f in receipt["auxiliary_fits"]),
                    "auxiliary_reused_fits": sum(f["reused"] for f in receipt["auxiliary_fits"]),
                }
                if round_index != source_round:
                    timing = seq._json(directory / "model/timing.json")
                    current["main_peak_allocated_cuda_bytes"] = timing["peak_allocated_cuda_bytes"]
                    current["main_peak_reserved_cuda_bytes"] = timing["peak_reserved_cuda_bytes"]
                if previous is not None:
                    previous["validation_nrmse_gain_after_batch"] = (
                        previous["combined_normalized_rmse"] - current["combined_normalized_rmse"])
                if receipt["outgoing_ids"]:
                    chosen = np.array([lookup[value] for value in receipt["outgoing_ids"]])
                    molecules = set(data.iloc[chosen].canonical_smiles)
                    new_molecules = molecules - set(data.iloc[labeled].canonical_smiles)
                    geometries.extend({"method": method, "seed": seed, "budget_before": budget,
                                       "distinct_molecules": len(molecules), "new_molecules": len(new_molecules), **row}
                                      for row in geometry_pairs(data, labeled, chosen))
                    current.update({"distinct_molecules": len(molecules), "new_molecules": len(new_molecules)})
                    artifact_path = directory / "acquisition_artifacts"
                    chosen_receipt = seq._json(artifact_path / "contract.json")
                    score_path = artifact_path / "singleton_scores.csv"
                    if score_path.exists():
                        table = pd.read_csv(score_path, dtype={"sample_id": str})
                        selected = table.sample_id.isin(receipt["outgoing_ids"])
                        scores = table.singleton_score.to_numpy()
                        if (table.sample_id.tolist() != pool_ids or selected.sum() != len(chosen)
                                or not np.isfinite(scores).all()):
                            raise RuntimeError("singleton scores do not match the sealed candidate order")
                        current["selected_mean_singleton_score"] = scores[selected].mean()
                        current["selected_mean_singleton_percentile"] = (rankdata(scores)[selected] / len(scores)).mean()
                    audit = chosen_receipt.get("audit", {})
                    if "initial_risk" in audit:
                        current["proxy_initial_risk"] = audit["initial_risk"]
                        current["proxy_final_risk"] = audit["final_risk"]
                    if "mean_pairwise_absolute_cosine" in audit:
                        current["gradient_absolute_cosine"] = audit["mean_pairwise_absolute_cosine"]
                    if "elapsed_seconds" in chosen_receipt:
                        current["acquisition_and_auxiliary_seconds"] = chosen_receipt["elapsed_seconds"]
                        costs[method] += chosen_receipt["elapsed_seconds"]
                    else:
                        seconds = sum(chosen_receipt["metadata"][name]
                                      for name in ("gradient_extraction_seconds", "selector_seconds"))
                        current["acquisition_and_auxiliary_seconds"] = seconds
                        costs[method] += seconds
                    next_labeled = np.r_[labeled, chosen]
                    next_pool = pool[~np.isin(pool, chosen)]
                    validate_trajectory_transition(
                        labeled_ids, pool_ids, receipt["outgoing_ids"],
                        data.iloc[next_labeled].sample_id.tolist(), data.iloc[next_pool].sample_id.tolist(),
                    )
                    labeled, pool = next_labeled, next_pool
                sealed_rounds.append(current)
                previous = current
            verified_windows[f"{method}-{seed}"] = window_receipts(window)
            seen.append(seed)
        if seen == CONFIG["stage_a"]["seeds"]:
            complete.append(method)
    response_path = args.output / "validation_local_response.csv"
    geometry_path = args.output / "outgoing_batch_geometry.csv"
    pd.DataFrame(responses).to_csv(response_path, index=False)
    pd.DataFrame(geometries).to_csv(geometry_path, index=False)
    mechanism_path = args.output / "window_round_mechanisms.csv"
    pd.DataFrame(sealed_rounds).to_csv(mechanism_path, index=False)
    atomic_json(args.output / "local_response_audit.json", {
        "stage": args.stage, "frozen_config_sha256": sha256_file(STUDY / "FROZEN_CONFIG.json"),
        "methods_with_complete_audit": complete, "total_cost_seconds": costs,
        "verified_window_round_receipts": verified_windows,
        "response_sha256": sha256_file(response_path), "geometry_sha256": sha256_file(geometry_path),
        "window_round_mechanisms_sha256": sha256_file(mechanism_path),
        "test_truth_access_count": 0,
    })


if __name__ == "__main__":
    main()
