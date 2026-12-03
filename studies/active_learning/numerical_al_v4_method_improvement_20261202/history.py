"""Audit accepted PureLLM and numerical batches against the same feature-only definitions."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import rankdata

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA
from ..numerical_al_v2_20261127.audit_purellm import PHYSICAL_KEYS, strict_pairs
from ..numerical_al_v2_20261127.posterior import ensemble_factors, qbc_scores
from ..numerical_al_v2_20261127.summarize_local_response import features
from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from ..numerical_al_v3_long_horizon_20261129.analyze_mechanisms import CHEMICAL_FEATURES, radii
from ..numerical_al_v3_long_horizon_20261129.fixed_chemical import fixed_chemical_matrix


STUDY = Path(__file__).resolve().parent
V3 = STUDY.parent / "numerical_al_v3_long_horizon_20261129"
V2 = STUDY.parent / "numerical_al_v2_20261127"
V2_EARLY = V2 / "receipts/a100_stage_a/full"
V3_REPORT = V3 / "reports/sealed_L1485"
SPLITS = STUDY.parent / "qgeognn_v2_row_sequential_b32/splits"
ARCHIVE_COMMIT = "1dbbdee0a732fad48156d957805c6b8a115bc575"
PURE = "purellm_astra_a7_m2"
SEEDS = (157, 887, 2357, 6101, 12203)
METHODS = ("gradient_ivr32", "core_set32", "hybrid", "cw_lcmd", "fixed_chemical32", "random", PURE)
BUDGETS = tuple(range(333, 1486, 32))
VISIBLE_SIGNALS = ("qbc_pool_percentile", "gradient_ivr_pool_percentile", "quantile_span_pool_percentile")
INTERVAL_COLUMNS = ("V1_q10", "V1_q90", "V2_q10", "V2_q90")
DRAW_LABELS = ("Gradient-IVR", "Core-set", "Hybrid K3", "CW-LCMD", "Fixed Chemical", "Random", "PureLLM A7/M2")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def verify(path, expected):
    require(sha256_file(path) == expected, f"{path}: digest mismatch")


def key_for(row):
    return (row["method"], int(row["seed"]), int(row["active_labels"]))


def rows_by_key(path):
    table = pd.read_csv(path, float_precision="round_trip")
    require(not table.duplicated(["method", "seed", "active_labels"]).any(), f"{path}: duplicate state")
    return {key_for(row): row for row in table.to_dict("records")}


def read_v3():
    receipt = read_json(V3_REPORT / "report_receipt.json")
    require(receipt["status"] == "PASS" and not receipt["test_truth_access_count"], "V3 report integrity")
    coverage_path = "mechanisms/round_coverage.csv"
    for name in ("per_round.csv", "batches.csv", coverage_path):
        verify(V3_REPORT / name, receipt["artifacts_sha256"][name])
    curves = rows_by_key(V3_REPORT / "per_round.csv")
    selections = rows_by_key(V3_REPORT / "batches.csv")
    geometries = rows_by_key(V3_REPORT / coverage_path)
    audit = read_json(V2_EARLY / "local_response/local_response_audit.json")
    require(audit["test_truth_access_count"] == 0, "V2 label integrity")
    for method in METHODS[:-1]:
        if method == "fixed_chemical32":
            continue
        for seed in SEEDS:
            directory = f"{method}-{seed}"
            for i, budget in enumerate(BUDGETS[:3]):
                location = V2_EARLY / "windows" / directory / f"round_{i:02d}/round_receipt.json"
                verify(location, audit["verified_window_round_receipts"][directory][i])
                record = read_json(location)
                key = (method, seed, budget)
                require(key_for(record) == key and not record["test_truth_access_count"], f"{key}: V2 source")
                selections[key] = {"outgoing_ids": json.dumps(record["outgoing_ids"]), "v2_record": record}
    require(len(curves) == 1110 and len(selections) == 1080, "V3 expected six complete trajectories per seed")
    return curves, selections, geometries


def verify_pure_archive(root):
    hashes = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        relative = Path(name.strip("*"))
        require(not relative.is_absolute() and ".." not in relative.parts and relative not in hashes,
                f"invalid PureLLM archive member {name}")
        verify(root / relative, digest)
        hashes[relative] = digest
    manifest = read_json(root / "archive_manifest.json")
    require(manifest["seeds"] == list(SEEDS) and len(hashes) == 40 and len(manifest["fit_archives"]) == 15,
            "incomplete published PureLLM archive")
    return manifest, hashes


def read_pure(root):
    manifest, hashes = verify_pure_archive(root)
    curves = pd.read_csv(root / "learning_curves.csv", float_precision="round_trip").assign(method=PURE)
    require(len(curves) == 185 and not curves.duplicated(["seed", "active_labels"]).any(), "PureLLM curves")
    points = {key_for(row): row for row in curves.to_dict("records")}
    selections = {}
    for seed in SEEDS:
        path = root / "selections" / f"seed_{seed}_accepted_rounds.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        split_hash = sha256_file(SPLITS / f"row_seed_{seed}.csv")
        for index, (budget, record) in enumerate(zip(BUDGETS[:-1], records, strict=True)):
            key = (PURE, seed, budget)
            before, after = points[key], points[(PURE, seed, budget + 32)]
            evidence = record["provenance"]
            choices = record["ordered_choices"]
            require(
                (record["seed"], record["round"], record["labels_before"], record["labels_after"])
                == (seed, index, budget, budget + 32)
                and [choice["rank"] for choice in choices] == list(range(1, 33))
                and before["checkpoint_sha256"] == evidence["previous_checkpoint_sha256"]
                and after["checkpoint_sha256"] == evidence["checkpoint_sha256"]
                and before["split_sha256"] == after["split_sha256"] == evidence["split_sha256"] == split_hash,
                f"{key}: accepted IDs, split, checkpoint or budget chain differs",
            )
            selections[key] = record
    archive_inventory = verify_pure_fits(root, manifest, hashes, points, selections)
    return points, selections, archive_inventory


def verify_pure_fits(root, manifest, hashes, curves, selections):
    """Verify checkpoint bytes and freezes, reading only prediction columns and role IDs."""
    audited = {}
    selected_files = {"best.pt", "transition.json", "batch_freeze.json", "fit_device.json", "fit_audit.json",
                      "observed_ids.json", "fit_scope.json", "predictions.csv.gz"}
    for chunk in manifest["fit_archives"]:
        relative = Path(chunk["file"])
        require(hashes[relative] == chunk["sha256"], f"{relative}: manifest digest")
        seed = chunk["seed"]
        inventory = {}
        count = 0
        with tarfile.open(root / relative, mode="r|gz") as archive:
            for member in archive:
                count += 1
                resource = Path(member.name)
                if resource.name not in selected_files:
                    continue
                require(member.isfile() and resource.parts[0] == f"seed_{seed}", f"{relative}: tar identity")
                budget = int(resource.parts[1].removeprefix("L"))
                files = inventory.setdefault(budget, {})
                require(resource.name not in files, f"{relative}: duplicate {resource}")
                raw = archive.extractfile(member).read()
                digest = sha256(raw).hexdigest()
                if resource.name == "best.pt":
                    files[resource.name] = digest
                elif resource.name == "predictions.csv.gz":
                    prediction = pd.read_csv(BytesIO(raw), compression="gzip", float_precision="round_trip",
                                             usecols=["sample_id", *INTERVAL_COLUMNS], dtype={"sample_id": str})
                    files[resource.name] = (digest, prediction)
                else:
                    files[resource.name] = (digest, json.loads(raw))
        require(count == chunk["file_count"], f"{relative}: tar member count")
        expected = BUDGETS[chunk["first_fit_round"]:chunk["last_fit_round"] + 1]
        require(set(inventory) == set(expected), f"{relative}: expected fit budgets")
        for budget in expected:
            key = (PURE, seed, budget)
            files = inventory[budget]
            audit = files["fit_audit.json"][1]
            checkpoint = files["best.pt"]
            require(key not in audited and checkpoint == curves[key]["checkpoint_sha256"] == audit["checkpoint_sha256"]
                    and not audit["test_labels_used_for_fit_or_checkpoint_selection"],
                    f"{key}: checkpoint, unique fit, or fit scope")
            row = {"seed": seed, "active_labels": budget, "checkpoint_sha256": checkpoint,
                   "checkpoint_state_sha256": audit["checkpoint_state_hash"],
                   "fit_archive": str(relative), "train_ids_sha256": audit["train_ids_hash"],
                   "validation_ids_sha256": audit["validation_ids_hash"]}
            if budget != 333:
                record = selections[(PURE, seed, budget - 32)]
                evidence = record["provenance"]
                choice_ids = [choice["frozen_candidate_id"] for choice in record["ordered_choices"]]
                freeze_digest, freeze = files["batch_freeze.json"]
                transition_digest, transition = files["transition.json"]
                require(choice_ids == freeze["batch_ids"] and freeze_digest == evidence["freeze_sha256"]
                        == transition["selection_freeze_sha256"]
                        and transition_digest == curves[key]["transition_file_sha256"]
                        and checkpoint == transition["checkpoint_sha256"], f"{key}: admitted freeze and trained batch")
                prediction_digest, prediction = files["predictions.csv.gz"]
                require(prediction_digest == curves[key]["prediction_sha256"] == transition["prediction_sha256"],
                        f"{key}: previous fit pool predictions lack checkpoint binding")
                row.update({"pool_predictions": prediction, "fit_device": files["fit_device.json"][1]["device_name"],
                            "fit_l_order_sha256": files["fit_scope.json"][1]["labeled_order_sha256"],
                            "fit_u_order_sha256": files["fit_scope.json"][1]["unlabeled_order_sha256"],
                            "observed_ids": files["observed_ids.json"][1]})
            else:
                row["fit_device"] = "shared L333 checkpoint"
            audited[key] = row
    require(len(audited) == 185, "PureLLM verified fit count")
    return audited


def strict_pair_index(metadata):
    """Precompute the physical comparisons once; missing context never counts as a strict pair."""
    clean = metadata.dropna(subset=list(PHYSICAL_KEYS))
    by_axis = {}
    for axis, left, right in strict_pairs(clean):
        by_axis.setdefault(axis, []).extend(product(left, right))
    return {axis: np.asarray(by_axis.get(axis, []), dtype=np.intp).reshape(-1, 2)
            for axis in (*CHEMICAL_FEATURES, "Flow mL/min")}


def count_pairs(index, labeled, chosen, size):
    membership = np.zeros(size, dtype=np.int8)
    membership[labeled] = 1
    membership[chosen] = 2
    rows = []
    for axis, pairs in index.items():
        a, b = membership[pairs].T
        internal = (a == 2) & (b == 2)
        to_l = (a + b == 3)
        touched = np.unique(np.r_[pairs[internal].ravel(), pairs[to_l & (a == 2), 0], pairs[to_l & (b == 2), 1]])
        rows.append({"axis": axis, "batch_internal_pairs": int(internal.sum()),
                     "batch_to_L_pairs": int(to_l.sum()), "rows_with_pair": len(touched)})
    return rows


def coverage_values(before, candidate_distance, chosen_positions, prefix):
    after = np.minimum(before, candidate_distance.min(axis=1))
    return {f"{prefix}_{key}": value for key, value in radii(before, after).items()} | {
        f"{prefix}_selected_nearest_L_mean": float(before[chosen_positions].mean()),
    }


def latent_values(latent_l, latent_u, pool_positions):
    before = cdist(latent_u, latent_l, metric="sqeuclidean").min(axis=1)
    centers = latent_u[pool_positions]
    return coverage_values(before, cdist(latent_u, centers, metric="sqeuclidean"), pool_positions, "latent") | {
        "latent_mean_pairwise_sq_distance": float(pdist(centers, "sqeuclidean").mean()),
    }


def initial_signals(capture_root, seed, l0, u0, checkpoint, frame):
    if capture_root is None:
        return None
    folder = capture_root / f"seed_{seed}_round_00"
    receipt = read_json(folder / "receipt.json")
    archives = folder / "arrays.npz"
    verify(archives, receipt["arrays_sha256"])
    require(receipt["source_checkpoint_sha256"] == checkpoint and receipt["test_truth_access_count"] == 0,
            f"L333 {seed}: capture not tied to shared checkpoint")
    with np.load(archives, allow_pickle=False) as data:
        labeled, pool = data["labeled"], data["pool"]
        require(np.array_equal(labeled, l0) and np.array_equal(pool, u0)
                and stable_hash(frame.iloc[labeled].sample_id.tolist()) == receipt["ordered_L_t_hash"]
                and stable_hash(frame.iloc[pool].sample_id.tolist()) == receipt["ordered_U_t_hash"],
                f"L333 {seed}: capture L/U order")
        latent = data["latent"]
        predictions = data["predictions"][:3, :len(u0), :]
    require(latent.shape == (3330, 128) and np.isfinite(latent).all(), f"L333 {seed}: invalid latent")
    scale = np.asarray([receipt["endpoint_scales"][axis] for axis in ("V1", "V2")])
    factors = ensemble_factors(predictions[:, :, [1, 4]] / scale)
    interval = predictions[0][:, [0, 2, 3, 5]]
    return latent, rankdata(qbc_scores(factors)) / len(u0), prediction_span_percentile(interval, scale)


def prediction_span_percentile(values, scale):
    require(values.ndim == 2 and values.shape[1] == 4 and np.isfinite(values).all(),
            "expected finite q10 and q90 output pairs")
    widths = values[:, [1, 3]] - values[:, [0, 2]]
    require(np.all(np.isfinite(scale)) and np.all(scale > 0), "invalid prediction scales")
    return rankdata(np.mean(np.abs(widths) / scale, axis=1)) / len(values), (widths < 0).any(axis=1)


def initial_gradient_percentiles(stage_a, seed, u0_ids):
    if stage_a is None:
        return None
    relative = Path("windows") / f"gradient_ivr32-{seed}" / "round_00"
    filename = "acquisition_artifacts/singleton_scores.csv"
    record = read_json(V2_EARLY / relative / "round_receipt.json")
    path = stage_a / relative / filename
    verify(path, record["files"][filename])
    scores = pd.read_csv(path, dtype={"sample_id": str}, float_precision="round_trip")
    require(scores.sample_id.tolist() == list(u0_ids) and np.isfinite(scores.singleton_score).all(),
            f"L333 {seed}: historical Gradient-IVR score order or values")
    return rankdata(scores.singleton_score) / len(scores)


def load_latent_replay(path, *, numerical=False):
    if path is None:
        return {}
    receipt = read_json(path.with_suffix(".receipt.json"))
    verify(path, receipt["csv_sha256"])
    require(receipt["new_fits"] == receipt["original_test_labels_used"] ==
            receipt["unrevealed_candidate_labels_used"] == 0, "invalid PureLLM latent replay receipt")
    table = pd.read_csv(path, float_precision="round_trip")
    if numerical:
        chosen = table.loc[table.selector.eq("actual_accepted_numerical")]
    else:
        chosen = table.loc[table.selector.eq("actual_accepted_purellm")].assign(method=PURE)
    require(not chosen.duplicated(["method", "seed", "active_labels"]).any()
            and len(chosen) == receipt["checkpoint_inferences"], "latent replay point count or duplicate state")
    return {key_for(row): row for row in chosen.to_dict("records")}


def summarize_rounds(pure, capture_root, gradient_stage_a, purellm_latent, numerical_latent):
    config = read_json(V3 / "FROZEN_CONFIG.json")
    verify(SOURCE_DATA, config["source_data_sha256"])
    frame = features()
    v3_curves, v3_batches, v3_geometries = read_v3()
    llm_curves, llm_batches, llm_fits = read_pure(pure)
    replayed = load_latent_replay(purellm_latent) | load_latent_replay(numerical_latent, numerical=True)
    rows, pairs, comparison, exported_batches = [], [], [], []
    for seed in SEEDS:
        partition = formal_partition(seed)
        l0 = partition.loc[partition.role.eq("l0"), "canonical_index"].to_numpy(int)
        u0 = partition.loc[partition.role.eq("u0"), "canonical_index"].to_numpy(int)
        outer = np.r_[l0, u0]
        outer_data = frame.iloc[outer].reset_index(drop=True)
        ids = outer_data.sample_id.to_numpy()
        lookup = {sample_id: i for i, sample_id in enumerate(ids)}
        molecules = outer_data.canonical_smiles.to_numpy()
        chemical = fixed_chemical_matrix(frame, l0, u0)
        contrasts = strict_pair_index(outer_data)
        initial_checkpoint = llm_curves[(PURE, seed, 333)]["checkpoint_sha256"]
        require(all(v3_curves[(method, seed, 333)]["checkpoint_sha256"] == initial_checkpoint for method in METHODS[:-1]),
                f"L333 {seed}: shared checkpoint mismatch")
        captured = initial_signals(capture_root, seed, l0, u0, initial_checkpoint, frame)
        gradient_percentiles = initial_gradient_percentiles(gradient_stage_a, seed, ids[333:])
        initial_receipt = V2_EARLY / "windows" / f"gradient_ivr32-{seed}" / "round_00/round_receipt.json"
        scales = read_json(initial_receipt)["fit"]["input"]["endpoint_scales"]
        scale = np.asarray([scales[axis] for axis in ("V1", "V2")], dtype=float)
        seed_rows = {}
        for method in METHODS:
            labeled = np.arange(333)
            pool = np.arange(333, len(outer))
            for budget in BUDGETS[:-1]:
                key = (method, seed, budget)
                is_pure = method == PURE
                if is_pure:
                    record = llm_batches[key]
                    selected_ids = [choice["frozen_candidate_id"] for choice in record["ordered_choices"]]
                    curve = llm_curves
                    score = "validation_nrmse_combined"
                else:
                    record = v3_batches[key]
                    selected_ids = json.loads(record["outgoing_ids"])
                    curve = v3_curves
                    score = "combined_normalized_rmse"
                    if source := record.get("v2_record"):
                        require(source["labeled_ids_hash"] == ids_hash(ids[labeled])
                                and source["pool_ids_hash"] == ids_hash(ids[pool]), f"{key}: V2 L/U hash mismatch")
                require(len(labeled) == budget and len(selected_ids) == len(set(selected_ids)) == 32,
                        f"{key}: invalid B32 length or duplicates")
                selected = np.asarray([lookup[x] for x in selected_ids], dtype=int)
                pool_pos = np.searchsorted(pool, selected)
                require(np.all(pool_pos < len(pool)) and np.array_equal(pool[pool_pos], selected), f"{key}: illegal B32")
                known, taken = set(molecules[labeled]), set(molecules[selected])
                before = chemical[np.ix_(pool, labeled)].min(axis=1)
                metrics = {"method": method, "seed": seed, "active_labels": budget,
                           "distinct_molecules": len(taken), "new_molecules": len(taken - known),
                           "labeled_molecules_before": len(known), "labeled_molecules_after": len(known | taken),
                           "labeled_molecule_fraction_after": len(known | taken) / len(set(molecules)),
                           "repeat_molecule_fraction": 1 - len(taken) / 32,
                           "chemical_mean_pairwise_distance": float(
                               chemical[np.ix_(selected, selected)][np.triu_indices(32, 1)].mean()),
                           "validation_nrmse_before": curve[key][score],
                           "validation_nrmse_after": curve[(method, seed, budget + 32)][score],
                           "validation_nrmse_gain": curve[key][score] - curve[(method, seed, budget + 32)][score]}
                metrics.update(coverage_values(before, chemical[np.ix_(pool, selected)], pool_pos, "chemical"))
                metrics.update({f"selected_levels_{field}": outer_data.iloc[selected][field].nunique()
                                for field in (*CHEMICAL_FEATURES, "Flow mL/min")})
                for contrast in count_pairs(contrasts, labeled, selected, len(outer)):
                    pairs.append({"method": method, "seed": seed, "active_labels": budget, **contrast})
                if archived := v3_geometries.get(key):
                    checked = ("distinct_molecules", "new_molecules", "chemical_mean_pairwise_distance",
                               "chemical_mean_reduction_fraction")
                    require(all(np.isclose(metrics[field], archived[field], rtol=2e-6, atol=1e-8) for field in checked),
                            f"{key}: recomputation disagrees with V3 published geometry")
                    metrics.update({field: value for field, value in archived.items() if field.startswith("latent_")})
                    metrics["latent_evidence"] = "sealed V3"
                if replay := replayed.get(key):
                    require(replay["checkpoint_sha256"] == curve[key]["checkpoint_sha256"]
                            and replay["ordered_L_sha256"] == stable_hash(ids[labeled].tolist())
                            and replay["ordered_U_sha256"] == stable_hash(ids[pool].tolist())
                            and replay["ordered_ids"] == json.dumps(selected_ids, separators=(",", ":")),
                            f"{key}: replay belongs to a different frozen state or accepted batch")
                    metrics.update({field: value for field, value in replay.items()
                                    if field.startswith("latent_") and np.isfinite(value)})
                    source = "PureLLM" if is_pure else "V2"
                    metrics["latent_evidence"] = f"archived {source} checkpoint, CPU inference"
                if budget == 333 and captured is not None:
                    latent, qbc_percentiles, span = captured
                    metrics.update(latent_values(latent[:333], latent[333:], pool_pos))
                    metrics["latent_evidence"] = "shared L333 capture"
                    metrics["qbc_pool_percentile"] = float(qbc_percentiles[pool_pos].mean())
                    ranks, crossed = span
                    metrics["quantile_span_pool_percentile"] = float(ranks[pool_pos].mean())
                    metrics["quantile_tail_crossing_pool_fraction"] = float(crossed.mean())
                    metrics["quantile_tail_crossing_batch_fraction"] = float(crossed[pool_pos].mean())
                if budget == 333 and gradient_percentiles is not None:
                    metrics["gradient_ivr_pool_percentile"] = float(gradient_percentiles[pool_pos].mean())
                if is_pure:
                    if budget != 333:
                        predictions = llm_fits[key]["pool_predictions"]
                        require(predictions.sample_id.tolist() == ids[pool].tolist(),
                                f"{key}: ordered predictions differ from pre-selection U")
                        ranks, crossed = prediction_span_percentile(
                            predictions[list(INTERVAL_COLUMNS)].to_numpy(), scale,
                        )
                        metrics["quantile_span_pool_percentile"] = float(ranks[pool_pos].mean())
                        metrics["quantile_tail_crossing_pool_fraction"] = float(crossed.mean())
                        metrics["quantile_tail_crossing_batch_fraction"] = float(crossed[pool_pos].mean())
                    fitted = llm_fits[(method, seed, budget + 32)]
                    next_l = [*ids[labeled], *selected_ids]
                    next_u = ids[np.delete(pool, pool_pos)].tolist()
                    require(set(fitted["observed_ids"]) == set(next_l)
                            and (fitted["fit_l_order_sha256"], fitted["fit_u_order_sha256"]) ==
                            (stable_hash(next_l), stable_hash(next_u))
                            and fitted["train_ids_sha256"] == ids_hash(next_l),
                            f"{key}: fit inputs do not equal the admitted L plus accepted B32 and remaining ordered U")
                    metrics.update({"purellm_accept_logical_index": record["provider"]["accepted_logical_index"],
                                    "purellm_recorded_first_decision": record["first_recorded_decision"],
                                    "purellm_served_model": record["provider"]["served_model"],
                                    "post_acquisition_fit_device": fitted["fit_device"]})
                rows.append(metrics)
                seed_rows[(method, budget)] = (metrics, set(selected_ids))
                exported_batches.append({"method": method, "seed": seed, "active_labels": budget,
                                         "ordered_ids": json.dumps(selected_ids, separators=(",", ":")),
                                         "ordered_ids_sha256": stable_hash(selected_ids),
                                         "source_checkpoint_sha256": curve[key]["checkpoint_sha256"]})
                labeled = np.r_[labeled, selected]
                pool = np.delete(pool, pool_pos)
        for budget in BUDGETS[:-1]:
            pure_row, pure_set = seed_rows[(PURE, budget)]
            for method in METHODS[:-1]:
                control, control_set = seed_rows[(method, budget)]
                comparison.append({"seed": seed, "active_labels": budget, "method": method,
                                   "comparison_scope": "shared L333 acquired state" if budget == 333 else
                                   "matched budget, separate trajectory states",
                                   "B32_overlap": len(pure_set & control_set),
                                   "B32_jaccard": len(pure_set & control_set) / len(pure_set | control_set),
                                   **{f"purellm_minus_{field}": pure_row[field] - control[field] for field in (
                                       "distinct_molecules", "new_molecules", "chemical_mean_reduction_fraction",
                                   )}})
    fit_rows = [{k: v for k, v in row.items() if k not in {"observed_ids", "pool_predictions"}}
                for row in llm_fits.values()]
    return rows, pairs, comparison, exported_batches, fit_rows


def plot_behavior(rows, pairs, output):
    from matplotlib import pyplot as plt

    data = pd.DataFrame(rows)
    geometry = pd.DataFrame(pairs)
    ea = geometry[geometry.axis.eq("EA_fraction")].rename(columns={"batch_to_L_pairs": "EA_batch_to_L_pairs"})
    data = data.merge(ea[["method", "seed", "active_labels", "EA_batch_to_L_pairs"]],
                      on=["method", "seed", "active_labels"], validate="one_to_one")
    outcomes = {
        "distinct_molecules": "Distinct molecules in B32",
        "new_molecules": "New molecules in B32",
        "labeled_molecule_fraction_after": "Cumulative molecule coverage",
        "chemical_mean_reduction_fraction": "Mean chemical radius reduction",
        "chemical_mean_pairwise_distance": "Mean within-batch chemical distance",
        "EA_batch_to_L_pairs": "Strict EA pairs between B32 and prior L",
    }
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for method, label in zip(METHODS, DRAW_LABELS, strict=True):
        track = data[data.method.eq(method)].groupby("active_labels")[list(outcomes)].mean()
        style = {"linewidth": 2.8, "color": "#202024"} if method == PURE else {"linewidth": 1.6}
        for ax, (field, title) in zip(axes.ravel(), outcomes.items(), strict=True):
            ax.plot(track.index, track[field], label=label, **style)
            ax.set_title(title, loc="left")
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Labeled rows before acquisition")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=len(METHODS), frameon=False)
    figure.suptitle("Accepted selection behavior across five seeds", x=0.03, ha="left")
    figure.tight_layout(rect=(0, 0.06, 1, 0.96))
    figure.savefig(output, dpi=175, bbox_inches="tight")
    plt.close(figure)


def write_phase_d_batches(path, batches, fit_rows):
    initial = {str(row["seed"]): row for row in batches if row["method"] == PURE and row["active_labels"] == 333}
    fitted = {str(row["seed"]): row for row in fit_rows if row["active_labels"] == 365}
    require(set(initial) == set(fitted) == set(map(str, SEEDS)), "incomplete Phase D source seeds")
    payload = {
        "first_batches": {seed: json.loads(row["ordered_ids"]) for seed, row in initial.items()},
        "archive_commit": ARCHIVE_COMMIT,
        "protocol": "PureLLM-A7/M2 Astra xhigh historical accepted rounds",
        "provenance": {
            seed: {"ordered_ids_sha256": row["ordered_ids_sha256"],
                   "shared_l333_checkpoint_sha256": row["source_checkpoint_sha256"],
                   "historical_l365_checkpoint_sha256": fitted[seed]["checkpoint_sha256"],
                   "historical_l365_fit_device": fitted[seed]["fit_device"]}
            for seed, row in initial.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_behavior(archive, capture_root, output, gradient_stage_a=None, phase_d_batches=None,
                   purellm_latent=None, numerical_latent=None):
    rows, pairs, comparison, batches, fit_rows = summarize_rounds(archive, capture_root, gradient_stage_a,
                                                                 purellm_latent, numerical_latent)
    require((len(rows), len(pairs), len(comparison), len(batches), len(fit_rows)) ==
            (1260, 6300, 1080, 1260, 185), "unexpected behavior output cardinality")
    output.mkdir(parents=True, exist_ok=True)
    for name, data in {
        "round_behavior": rows, "strict_condition_pairs": pairs, "purellm_paired_behavior": comparison,
        "accepted_batch_ids": batches, "purellm_fit_provenance": fit_rows,
    }.items():
        pd.DataFrame(data).to_csv(output / f"{name}.csv", index=False)
    plot_behavior(rows, pairs, output / "selection_behavior.png")
    if phase_d_batches is not None:
        write_phase_d_batches(phase_d_batches, batches, fit_rows)
    receipt = {
        "status": "PASS",
        "purellm_archive_commit": ARCHIVE_COMMIT,
        "purellm_checksum_files_verified": 40,
        "purellm_checkpoint_bytes_verified": len(fit_rows),
        "batch_count": len(rows),
        "round_comparison_count": len(comparison),
        "latent_rows": sum("latent_evidence" in row for row in rows),
        "latent_source_counts": {source: sum(row.get("latent_evidence") == source for row in rows)
                                 for source in sorted({row["latent_evidence"] for row in rows if "latent_evidence" in row})},
        "replayed_latent_input_sha256": {scope: sha256_file(path) for scope, path in (
            ("purellm", purellm_latent), ("inherited_v2", numerical_latent),
        ) if path is not None},
        "signal_rows": {signal: sum(signal in row for row in rows) for signal in VISIBLE_SIGNALS},
        "original_test_labels_used": 0,
        "unrevealed_candidate_labels_used": 0,
        "new_fits": 0,
        "new_api_calls": 0,
    }
    receipt["artifacts_sha256"] = {
        path.name: sha256_file(path) for path in sorted(output.iterdir()) if path.name in {"round_behavior.csv", "strict_condition_pairs.csv", "purellm_paired_behavior.csv",
                            "accepted_batch_ids.csv", "purellm_fit_provenance.csv", "selection_behavior.png"}
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--purellm-archive", type=Path, required=True)
    parser.add_argument("--l333-capture", type=Path)
    parser.add_argument("--gradient-stage-a", type=Path)
    parser.add_argument("--phase-d-batches", type=Path)
    parser.add_argument("--purellm-latent", type=Path)
    parser.add_argument("--numerical-latent", type=Path)
    parser.add_argument("--output", type=Path, default=STUDY / "behavior")
    args = parser.parse_args()
    receipt = write_behavior(args.purellm_archive, args.l333_capture, args.output, args.gradient_stage_a,
                             args.phase_d_batches, args.purellm_latent, args.numerical_latent)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
