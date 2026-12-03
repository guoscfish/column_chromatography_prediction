"""Diagnose archived Facility Location and Core-set selections using sealed inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.cache import verify_cache
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.active_learning_v2.runner import predict_outputs
from src.qgeognn_al.artifacts import sha256_file
from ..numerical_al_v2_20261127.states import load_model
from ..numerical_al_v3_long_horizon_20261129.phase_integrity import checked_array
from .facility import _coverage_profile
from .history import V3_REPORT, features, formal_partition, initial_signals, require, verify

STUDY = Path(__file__).resolve().parent
SELECTORS = ("core_set", "facility_fixed")
SEEDS = (157, 887, 2357, 6101, 12203)
BUDGETS = (333, 525, 813, 1005, 1229)
CONDITIONS = ("EA_fraction", "V/ul", "Volume of loading solvent/ul", "loading solvent")
METRICS = (
    "combined_normalized_rmse", "V1_rmse", "V2_rmse", "V1_mae", "V2_mae", "V1_r2", "V2_r2",
)


def read_json(path):
    return json.loads(path.read_text())


def ordinal_percentile(values):
    return rankdata(values, method="average") / len(values)


def mask_at(values, quantile, tail):
    cut = np.quantile(values, quantile)
    return values >= cut if tail == "upper" else values <= cut


def conditioned_batch_metrics(frame, labeled, pool, chosen, distances_to_l):
    left = frame.iloc[labeled]
    candidates = frame.iloc[pool]
    picked = candidates.iloc[chosen]
    known = set(left.canonical_smiles)
    undercovered = candidates.loc[mask_at(distances_to_l, 0.95, "upper")]
    record = {
        "distinct_molecules": int(picked.canonical_smiles.nunique()),
        "new_molecules": len(set(picked.canonical_smiles) - known),
        "selected_molecules_in_labeled_support_tail": len(
            set(picked.canonical_smiles) & set(undercovered.canonical_smiles)
        ),
        "labeled_support_tail_molecules": int(undercovered.canonical_smiles.nunique()),
        "selected_median_pool_rows_per_molecule": float(
            picked.canonical_smiles.map(candidates.canonical_smiles.value_counts()).median()
        ),
    }
    for column in CONDITIONS:
        record[f"levels_{column}"] = int(picked[column].nunique())
        record[f"new_levels_{column}"] = len(set(picked[column].dropna()) - set(left[column].dropna()))
    combinations = ["canonical_smiles", *CONDITIONS]
    seen = set(left.loc[:, combinations].dropna().itertuples(index=False, name=None))
    distinct = set(picked.loc[:, combinations].dropna().itertuples(index=False, name=None))
    record["distinct_molecule_condition_tuples"] = len(distinct)
    record["new_molecule_condition_tuples"] = len(distinct - seen)
    return record


def subsets(signals):
    groups = {
        "dense_knn10": mask_at(signals["knn10"], 0.25, "lower"),
        "sparse_knn10": mask_at(signals["knn10"], 0.75, "upper"),
        "isolated_knn10": mask_at(signals["knn10"], 0.95, "upper"),
        "undercovered": mask_at(signals["nearest_l"], 0.95, "upper"),
        "extreme_undercovered": mask_at(signals["nearest_l"], 0.99, "upper"),
    }
    groups["undercovered_dense"] = groups["undercovered"] & groups["dense_knn10"]
    groups["undercovered_not_dense"] = groups["undercovered"] & ~groups["dense_knn10"]
    for name, values in signals.items():
        if name not in ("knn10", "nearest_l"):
            groups[f"top10_{name}"] = mask_at(values, 0.90, "upper")
    return groups


def selection_geometry(identity, frame, labeled, pool, u0, latent, selections, candidate_signals):
    bank_l, bank_u = latent[:len(labeled)], latent[len(labeled):]
    before = cdist(bank_u, bank_l, "sqeuclidean").min(axis=1)
    pool_distances = cdist(bank_u, bank_u, "sqeuclidean")
    np.fill_diagonal(pool_distances, np.inf)
    knn = np.partition(pool_distances, kth=9, axis=1)[:, :10].mean(axis=1)
    del pool_distances
    signals = {"knn10": knn, "nearest_l": before, **candidate_signals}
    ranks = {name: ordinal_percentile(value) for name, value in signals.items()}
    masks = subsets(signals)
    profiles, batches, subgroups, tails = [], [], [], []
    historical = np.isin(u0, labeled)
    require(np.array_equal(u0[~historical], pool), "fixed-U0 vs current U order")
    for method, chosen in selections.items():
        candidate_distances = cdist(bank_u, bank_u[chosen], "sqeuclidean")
        winner = candidate_distances.argmin(axis=1)
        after = np.minimum(before, candidate_distances.min(axis=1))
        nearest_u0_before = np.zeros(len(u0))
        nearest_u0_before[~historical] = before
        nearest_u0_after = np.zeros(len(u0))
        nearest_u0_after[~historical] = after
        unit = {**identity, "selector": method}
        for reference, pre, post in (
            ("current_u", before, after), ("fixed_u0", nearest_u0_before, nearest_u0_after),
        ):
            profiles.append({
                **unit, "reference": reference, "reference_size": len(pre),
                **{f"before_{k}": v for k, v in _coverage_profile(pre).items()},
                **{f"after_{k}": v for k, v in _coverage_profile(post).items()},
            })
        info = conditioned_batch_metrics(frame, labeled, pool, chosen, before)
        batches.append({
            **unit, **info, "batch_size": len(chosen),
            **{f"mean_percentile_{key}": float(value[chosen].mean()) for key, value in ranks.items()},
        })
        for name, mask in masks.items():
            count = int(mask.sum())
            take = int(mask[chosen].sum())
            before_mean = float(before[mask].mean()) if count else None
            after_mean = float(after[mask].mean()) if count else None
            subgroups.append({
                **unit, "subgroup": name, "pool_count": count, "pool_fraction": count / len(pool),
                "picked_count": take, "picked_fraction": take / len(chosen),
                "enrichment": (take / len(chosen)) / (count / len(pool)) if count else None,
                "covered_rows": int((after[mask] < before[mask] - 1e-9).sum()),
                "before_mean": before_mean, "after_mean": after_mean,
                "relative_improvement": (before_mean - after_mean) / before_mean if before_mean else None,
                "after_p95": float(np.quantile(after[mask], .95)) if count else None,
            })
        for index in np.argsort(-after, kind="stable")[:5]:
            meta = frame.iloc[pool[index]]
            improved = after[index] < before[index] - 1e-9
            tails.append({
                **unit, "sample_id": meta.sample_id, "canonical_smiles": meta.canonical_smiles,
                **{key: meta[key] for key in CONDITIONS},
                "before_nearest_sq": before[index], "after_nearest_sq": after[index],
                "knn10_percentile": ranks["knn10"][index], "before_nearest_l_percentile": ranks["nearest_l"][index],
                "q50_v1_percentile": ranks["q50_v1"][index], "q50_v2_percentile": ranks["q50_v2"][index],
                "qspan_v1_percentile": ranks["qspan_v1"][index], "qspan_v2_percentile": ranks["qspan_v2"][index],
                "nearest_new_center_id": frame.iloc[pool[chosen[winner[index]]]].sample_id if improved else None,
                "selected": bool(index in chosen), "improved": bool(improved),
            })
    return profiles, batches, subgroups, tails


def bound_graphs(cache, partition, seed, source_digest, graph_digest):
    path = cache / f"context_{seed}" / "scrubbed_graphs.pt"
    contract = read_json(path.with_suffix(".pt.contract.json"))["contract"]
    require(verify_cache(path, contract)
            and contract["outer_seed"] == seed and contract["source_sha256"] == source_digest
            and contract["source_graph_cache_sha256"] == graph_digest
            and contract["partition_hash"] == stable_hash(partition.to_dict("list")),
            f"seed {seed}: graph cache not bound to the canonical split")
    atom, angle = torch.load(path, map_location="cpu", weights_only=False)
    require(not any(torch.count_nonzero(graph.y) for graph in atom), f"seed {seed}: graph labels not scrubbed")
    return atom, angle


def frozen_study(args):
    report = read_json(V3_REPORT / "report_receipt.json")
    require(report["status"] == "PASS" and report["test_truth_access_count"] == 0, "V3 source report seal")
    sources = {name: V3_REPORT / name for name in ("per_round.csv", "mechanisms/validation_local_response.csv")}
    for name, path in sources.items():
        verify(path, report["artifacts_sha256"][name])
    frozen_path = STUDY / "diagnostics" / "frozen_batches.csv"
    check_path = STUDY / "diagnostics" / "facility_equivalence.json"
    order_hashes = {(r["seed"], r["method"], r["budget"]): r["ordered_B32_positions_sha256"]
                    for r in read_json(check_path)["results"]}
    integrity = read_json(STUDY / "DELIVERY_RECEIPT.json")["files_sha256"]
    for path in (frozen_path, check_path):
        verify(path, integrity[str(path.relative_to(STUDY))])
    reference_batches = pd.read_csv(frozen_path).set_index(["source_method", "seed", "budget", "selector"])
    features_only = features()
    source_contract = read_json(V3_REPORT.parent.parent / "FROZEN_CONFIG.json")
    source_digest, graph_digest = (source_contract[key] for key in ("source_data_sha256", "graph_cache_sha256"))
    curve = pd.read_csv(sources["per_round.csv"]).set_index(["method", "seed", "active_labels"])
    local = pd.read_csv(sources["mechanisms/validation_local_response.csv"])
    elapsed_inference = []
    rows = {key: [] for key in ("coverage_profiles", "batch_profiles", "subgroups", "tail_examples",
                               "historical_validation_changes", "historical_response_changes")}
    for seed in SEEDS:
        partition = formal_partition(seed)
        l0, u0 = [partition.loc[partition.role.eq(role), "canonical_index"].to_numpy(int) for role in ("l0", "u0")]
        ids = partition.sample_id.to_numpy()
        require(np.array_equal(ids, features_only.sample_id.to_numpy()), "feature-only canonical alignment")
        atom, angle = bound_graphs(args.cache, partition, seed, source_digest, graph_digest)
        for budget in BUDGETS:
            round_index = (budget - 333) // 32
            source_method = "fixed_chemical32" if budget == 333 else "core_set32"
            folder = args.v3 / "rounds" / f"{source_method}-{seed}" / f"round_{round_index:02d}"
            file = folder / "fit_receipt.json"
            source = curve.loc[(source_method, seed, budget)]
            verify(file, source.fit_receipt_sha256)
            receipt = read_json(file)
            labeled, pool, latent = (checked_array(folder, receipt, name)
                                     for name in ("labeled_indices", "unlabeled_indices", "latent"))
            require(len(labeled) == budget and np.array_equal(labeled[:len(l0)], l0)
                    and len(set(labeled)) == budget and latent.shape == (len(labeled) + len(pool), 128)
                    and np.array_equal(pool, u0[~np.isin(u0, labeled[len(l0):])])
                    and (stable_hash(ids[labeled].tolist()), stable_hash(ids[pool].tolist()))
                    == (receipt["labeled_ids_hash"], receipt["pool_ids_hash"])
                    and receipt["test_truth_access_count"] == 0 and np.isfinite(latent).all(),
                    f"{seed}/L{budget}: archived latent state integrity")
            checkpoint = folder / "model/best.pt"
            verify(checkpoint, source.checkpoint_sha256)
            require(source.checkpoint_sha256 == receipt["fit"]["checkpoint_sha256"], "checkpoint differs from fit")
            model = load_model(checkpoint, receipt["fit"]["checkpoint_state_hash"]).cpu()
            started = perf_counter()
            predictions, ordered = predict_outputs(model, atom, angle, pool, batch_size=128)
            elapsed_inference.append(perf_counter() - started)
            require(np.array_equal(ordered, pool), "inference candidate ordering")
            qspan = predictions[:, [2, 5]] - predictions[:, [0, 3]]
            signals = {"q50_v1": predictions[:, 1], "q50_v2": predictions[:, 4],
                       "qspan_v1": qspan[:, 0], "qspan_v2": qspan[:, 1]}
            if budget == 333 and args.capture:
                _, signals["qbc"], _ = initial_signals(args.capture, seed, l0, u0, source.checkpoint_sha256, features_only)
            pool_positions = {sample_id: position for position, sample_id in enumerate(ids[pool])}
            picked = {}
            for method in SELECTORS:
                row = reference_batches.loc[("core_set32", seed, budget, method)]
                batch = np.asarray([pool_positions[sample_id] for sample_id in json.loads(row.selected_ids)])
                require(len(batch) == len(set(batch)) == 32, "frozen batch must have 32 unique candidates")
                picked[method] = batch
            require(stable_hash(picked["facility_fixed"].tolist()) == order_hashes[(seed, "core_set32", budget)],
                    "FL positions differ from the final implementation seal")
            identity = {
                "seed": seed, "budget": budget, "source_method": "core_set32",
                "checkpoint_sha256": source.checkpoint_sha256, "fit_receipt_sha256": source.fit_receipt_sha256,
                "qspan_crossing_v1": float((qspan[:, 0] < 0).mean()), "qspan_crossing_v2": float((qspan[:, 1] < 0).mean()),
            }
            groups = selection_geometry(identity, features_only, labeled, pool, u0, latent, picked, signals)
            for key, group in zip(("coverage_profiles", "batch_profiles", "subgroups", "tail_examples"),
                                  groups, strict=True):
                rows[key].extend(group)
            archived_before, archived_after = (curve.loc[("core_set32", seed, b)] for b in (budget, budget + 32))
            rows["historical_validation_changes"].extend(
                {**identity, "evidence": "observed archived Core-set transition", "metric": metric,
                 "before": archived_before[metric], "after": archived_after[metric],
                 "after_minus_before": archived_after[metric] - archived_before[metric]} for metric in METRICS
            )
            filtered = local.loc[local.method.eq("core_set32") & local.seed.eq(seed)]
            first, last = (filtered.loc[filtered.active_labels.eq(b)].set_index(["axis", "endpoint"])
                           for b in (budget, budget + 32))
            for axis, endpoint in first.index.intersection(last.index):
                for metric in ("difference_mae_ml", "sign_accuracy_0p1ml", "direction_confirmed_at_least_0p1ml"):
                    first_value, last_value = first.loc[(axis, endpoint), metric], last.loc[(axis, endpoint), metric]
                    rows["historical_response_changes"].append({
                        **identity, "evidence": "observed archived Core-set transition", "axis": axis,
                        "endpoint": endpoint, "strict_pairs": int(first.loc[(axis, endpoint), "strict_level_pairs"]),
                        "metric": metric, "before": first_value, "after": last_value,
                        "after_minus_before": last_value - first_value,
                    })
        print(f"verified Core-set seed {seed}, {len(elapsed_inference)} CPU inferences", flush=True)
    return rows, elapsed_inference, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3", type=Path, required=True, help="local copy of the sealed V3 states")
    parser.add_argument("--cache", type=Path, required=True, help="prior SHA-bound label-scrubbed CPU graph caches")
    parser.add_argument("--capture", type=Path, help="shared L333 committee captures")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        rows, elapsed, sources = frozen_study(args)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in rows.items():
        pd.DataFrame(records).to_csv(args.output / f"{name}.csv", index=False)
    receipt = {
        "cpu_candidate_checkpoint_inferences": len(elapsed),
        "candidate_predictions_per_inference": "current U rows only",
        "cpu_inference_seconds_sum": sum(elapsed),
        "cpu_wall_seconds": perf_counter() - started,
        "source_sha256": {**{name: sha256_file(path) for name, path in sources.items()},
                          **{name: sha256_file(STUDY / "diagnostics" / name)
                             for name in ("frozen_batches.csv", "facility_equivalence.json")}},
        "rows_by_table": {name: len(records) for name, records in rows.items()},
        "artifact_sha256": {name: sha256_file(args.output / f"{name}.csv") for name in rows},
        "torch": torch.__version__, "gpu_fits": 0, "gradient_extractions": 0,
        "selector_recomputations": 0, "paid_api_calls": 0, "test_truth_reads": 0, "candidate_truth_reads": 0,
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
