#!/usr/bin/env python3
"""Summarize sealed EIT CUDA rounds and gate test evaluation on the full study."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.benchmark_protocol import load_features
from src.qgeognn_al.active_learning_v2.lcmd import _squared_distances
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, ids_hash, stable_hash
from src.qgeognn_al.active_learning_v2.sequential_acquisition import validate_trajectory_transition
from src.qgeognn_al.active_learning_v2.sequential_reporting import labels_to_target
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.training.predictor import atomic_json
from studies.active_learning.nocw_free_selection_diagnostics_20261101.condition_metrics import (
    _canonical_conditions,
    compute_condition_metrics,
)

SEEDS = tuple(seq.CONFIRMATION_SEEDS)
METHODS = ("random", "hybrid", "center_width_lcmd")
BUDGETS = tuple(range(333, 1486, 32))
PAIRS = (("hybrid", "random"), ("center_width_lcmd", "random"), ("hybrid", "center_width_lcmd"))
WINDOWS = {"full": (333, 1485), "early": (333, 717), "middle": (717, 1101), "late": (1101, 1485)}
METRICS = (
    "combined_normalized_rmse", "V1_nrmse", "V2_nrmse", "combined_rmse", "V1_rmse", "V2_rmse",
    "combined_mae", "V1_mae", "V2_mae", "combined_r2", "V1_r2", "V2_r2",
)
PREDICTION_COLUMNS = tuple(f"{target}_{quantile}" for target in ("V1", "V2") for quantile in ("q10", "q50", "q90"))


def read_json(path):
    return json.loads(path.read_text())


def atomic_csv(frame, path):
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def discover_runs(root):
    runs = {}
    for path in sorted((root / "trajectories").glob("*/run_contract.json")):
        run = read_json(path)
        if run.get("kind") != "formal_cuda_three_methods":
            continue
        method = run["method"]
        if method == "cw_lcmd":
            method = "center_width_lcmd"
        key = (method, int(run["outer_seed"]))
        require(key in {(m, s) for m in METHODS for s in SEEDS}, f"unexpected formal trajectory {key}")
        require(key not in runs, f"duplicate formal trajectory {key}")
        require(run["budgets"] == list(BUDGETS) and run["run_id"] == path.parent.name,
                f"unexpected formal budget schedule or run ID: {path}")
        runs[key] = (path.parent, run)
    return runs


def sealed_rounds(output, method):
    paths = sorted((output / "rounds" / method).glob("round_*/contract.json"))
    for index, path in enumerate(paths):
        require(path.parent.name == f"round_{index:02d}" and index < len(BUDGETS),
                f"noncontiguous or unexpected round receipt {path}")
        record = read_json(path)
        require(record["status"] == "FROZEN_BEFORE_TEST_TRUTH" and record["test_truth_access_count"] == 0,
                f"round lacks a pre-test seal {path}")
        require(record["input"]["round"] == index, f"round number mismatch {path}")
        require(record["input"]["active_label_count"] == BUDGETS[index], f"budget mismatch {path}")
        yield index, path.parent, record


def labeled_ids(directory, file):
    return np.load(directory / file, allow_pickle=False).astype(str).tolist()


def selection_ids(directory, file):
    return pd.read_csv(directory / file, dtype={"sample_id": str}).sample_id.tolist()


def verify_global_freeze(runs, rounds, partitions, output):
    require(set(runs) == {(m, s) for m in METHODS for s in SEEDS},
            "test evaluation requires all 15 formal trajectories")
    entries = []
    seed_initializations = {seed: set() for seed in SEEDS}
    seed_scales = {seed: set() for seed in SEEDS}
    training_hashes = set()
    device_policies = set()
    source_hash = sha256_file(seq.SOURCE_DATA)
    graph_hash = sha256_file(seq.SOURCE_GRAPH_CACHE)
    for (method, seed), (run_output, run) in sorted(runs.items()):
        require(run["canonical_source_sha256"] == source_hash and run["canonical_graph_cache_sha256"] == graph_hash,
                f"formal input data hash mismatch {run_output}")
        training_hashes.add(stable_hash(run["training"]))
        device_policies.add(stable_hash({key: run[key] for key in (
            "packages", "python", "cuda", "cudnn", "device_name", "device_capability", "float32_precision",
            "deterministic_algorithms", "cublas_workspace_config")}))
        completed = rounds[method, seed]
        require(len(completed) == len(BUDGETS), f"incomplete formal trajectory {method}/{seed}")
        path = run_output / "trajectory.json"
        trajectory = read_json(path)
        require(trajectory["status"] == "FROZEN_BEFORE_TEST_TRUTH" and trajectory["test_truth_access_count"] == 0,
                f"trajectory lacks a pre-test seal: {path}")
        require(trajectory["outer_seed"] == seed and trajectory["method"] == run["method"] and
                trajectory["final_active_labels"] == BUDGETS[-1] and
                trajectory["round_points"] == len(BUDGETS), f"trajectory identity or schedule changed: {path}")
        hashes = [stable_hash(record) for _, _, record in completed]
        require(hashes == trajectory["round_contract_hashes"], f"trajectory/round hash mismatch: {path}")
        seq._assert_protected(completed[0][1].parent, trajectory.get("files", {}))
        split = partitions[seed]
        previous_l = split.loc[split.role.eq("l0"), "sample_id"].astype(str).tolist()
        previous_u = split.loc[split.role.eq("u0"), "sample_id"].astype(str).tolist()
        outgoing = []
        selections = []
        for index, directory, record in completed:
            seq._verify_round_artifacts(directory, record)
            current_l = labeled_ids(directory, "labeled_ids.npy")
            current_u = labeled_ids(directory, "unlabeled_ids.npy")
            incoming = selection_ids(directory, "selected_batch.csv")
            require(incoming == outgoing, f"round does not use preceding ordered batch {directory}")
            if index:
                validate_trajectory_transition(previous_l, previous_u, incoming, current_l, current_u)
                selections.extend(incoming)
            else:
                require(current_l == previous_l and current_u == previous_u,
                        f"training began from a different state {directory}")
            if index + 1 < len(BUDGETS):
                outgoing = selection_ids(directory, "acquisition_artifacts/selected_next_batch.csv")
                require(len(outgoing) == len(set(outgoing)) == 32 and set(outgoing) <= set(current_u),
                        f"invalid outgoing batch {directory}")
            else:
                outgoing = []
            require(record["outgoing_selected_ids_hash"] == stable_hash(outgoing),
                    f"outgoing batch hash mismatch {directory}")
            previous_l, previous_u = current_l, current_u
            seed_initializations[seed].add(record["initialization_hash"])
        scaling = read_json(run_output / "rounds/context.json")["contract"]["preprocessing"]["target_scales"]
        seed_scales[seed].add(stable_hash(scaling))
        require(stable_hash(selections) == trajectory["selected_ids_hash"] and
                ids_hash(previous_l) == trajectory["final_L_t_ids_hash"] and
                ids_hash(previous_u) == trajectory["final_U_t_ids_hash"],
                f"trajectory's terminal state differs from sealed rounds: {path}")
        entries.append({"method": method, "seed": seed, "trajectory_sha256": sha256_file(path),
                        "run_contract_sha256": sha256_file(run_output / "run_contract.json"),
                        "round_contract_hashes": hashes})
    require(all(len(values) == 1 for values in seed_initializations.values()),
            "member-0 initialization diverged across methods or rounds")
    require(all(len(values) == 1 for values in seed_scales.values()),
            "target scales diverged across paired methods")
    require(len(training_hashes) == len(device_policies) == 1,
            "formal runs do not share one training configuration and CUDA environment")
    freeze = {"state": "FROZEN_BEFORE_TEST_TRUTH", "test_truth_access_count_at_freeze": 0,
              "source_data_sha256": source_hash, "graph_cache_sha256": graph_hash, "trajectories": entries}
    path = output / "global_pre_test_freeze.json"
    if path.exists():
        require(read_json(path) == freeze, f"pre-test freeze changed: {path}")
    else:
        atomic_json(path, freeze)


def add_combined_metrics(row, scales):
    result = {key: float(row[key]) for key in (
        "combined_normalized_rmse", "V1_rmse", "V2_rmse", "V1_mae", "V2_mae", "V1_r2", "V2_r2")}
    for target in ("V1", "V2"):
        result[f"{target}_nrmse"] = result[f"{target}_rmse"] / scales[target]
    result["combined_rmse"] = float(np.hypot(result["V1_rmse"], result["V2_rmse"]) / np.sqrt(2))
    for name in ("mae", "r2"):
        result[f"combined_{name}"] = (result[f"V1_{name}"] + result[f"V2_{name}"]) / 2
    require(np.isfinite(list(result.values())).all(), "non-finite evaluation metric")
    return result


def validation_metrics(directory, fit, scales):
    history = pd.read_csv(directory / "model/history.csv")
    row = history.loc[history.epoch.eq(fit["best_epoch"])]
    require(len(row) == 1 and len(history) == fit["epochs_run"], f"fit history mismatch: {directory}")
    metrics = add_combined_metrics({key.removeprefix("validation_"): value for key, value in row.iloc[0].items()
                                    if key.startswith("validation_")}, scales)
    require(np.isclose(metrics["combined_normalized_rmse"], fit["best_validation_combined_normalized_rmse"], rtol=0, atol=1e-12),
            f"best checkpoint score differs from sealed audit: {directory}")
    return metrics


def test_metrics(directory, ids, truth, scales):
    frame = pd.read_csv(directory / "model/predictions.csv.gz", dtype={"sample_id": str})
    require(tuple(frame.columns) == ("sample_id", *PREDICTION_COLUMNS) and frame.sample_id.tolist() == ids,
            f"test prediction column or row order mismatch: {directory}")
    values = frame[list(PREDICTION_COLUMNS)].to_numpy(float)
    require(np.isfinite(values).all(), f"non-finite test prediction: {directory}")
    return add_combined_metrics(point_metrics(truth, values, scales), scales)


def grouped_statistics(frame, groups, columns):
    summary = frame.groupby(groups, sort=True)[list(columns)].agg(["count", "mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    return summary.reset_index()


def paired_rows(frame, keys, metrics):
    frames = []
    for left, right in PAIRS:
        lhs = frame.loc[frame.method.eq(left), [*keys, *metrics]]
        rhs = frame.loc[frame.method.eq(right), [*keys, *metrics]]
        matched = lhs.merge(rhs, on=keys, suffixes=("_a", "_b"), validate="one_to_one")
        paired = matched[keys].copy()
        paired["method_a"], paired["method_b"] = left, right
        for metric in metrics:
            paired[f"delta_{metric}"] = matched[f"{metric}_a"] - matched[f"{metric}_b"]
        frames.append(paired)
    return pd.concat(frames, ignore_index=True)


def curve_summary(frame):
    areas = []
    targets = []
    for (split, seed, method), curve in frame.groupby(["split", "seed", "method"], sort=True):
        curve = curve.sort_values("budget")
        for window, (start, end) in WINDOWS.items():
            selected = curve.loc[curve.budget.between(start, end)]
            if selected.budget.tolist() != list(range(start, end + 1, 32)):
                continue
            raw = float(np.trapezoid(selected.combined_normalized_rmse, selected.budget))
            areas.append({"split": split, "seed": seed, "method": method, "window": window,
                          "start_budget": start, "end_budget": end,
                          "aulc": raw, "normalized_aulc": raw / (end - start)})
        reference = frame.loc[frame.split.eq(split) & frame.seed.eq(seed) & frame.method.eq("random") &
                              frame.budget.eq(BUDGETS[-1]), "combined_normalized_rmse"]
        if curve.budget.tolist() == list(BUDGETS) and len(reference) == 1:
            threshold = float(reference.iloc[0])
            labels = labels_to_target(curve.budget.to_numpy(), curve.combined_normalized_rmse.to_numpy(), threshold)
            targets.append({"split": split, "seed": seed, "method": method,
                            "target_random_final_nrmse": threshold, "labels_to_target": labels,
                            "reached": labels is not None})
    return pd.DataFrame(areas), pd.DataFrame(targets)


def molecule_metadata():
    features = load_features(seq.SOURCE_DATA)
    metadata = {}
    for record in features.to_dict("records"):
        sample_id = str(record.pop("sample_id"))
        metadata[sample_id] = {"smiles": record.pop("canonical_smiles"), "conditions": record}
    smiles = sorted({row["smiles"] for row in metadata.values()})
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fingerprints = [generator.GetFingerprint(Chem.MolFromSmiles(value)) for value in smiles]
    lookup = dict(zip(smiles, fingerprints))
    conditions = {sample_id: _canonical_conditions(record) for sample_id, record in metadata.items()}
    return metadata, lookup, conditions


def distribution(row, signal, values):
    values = np.asarray(values, dtype=float)
    require(values.size > 0 and np.isfinite(values).all(), f"invalid {signal} signal values")
    for label, value in zip(("min", "p25", "median", "p75", "max"), np.quantile(values, [0, .25, .5, .75, 1])):
        row[f"{signal}_{label}"] = float(value)


def batch_metrics(metadata, fingerprints, conditions, outer, labeled, selected):
    prev = {metadata[value]["smiles"] for value in labeled}
    selected_mols = [metadata[value]["smiles"] for value in selected]
    acquired = set(selected_mols)
    outer_mols = {metadata[value]["smiles"] for value in outer}
    conditions_before = {conditions[value] for value in labeled if conditions[value] is not None}
    conditions_after = conditions_before | {conditions[value] for value in selected if conditions[value] is not None}
    conditions_outer = {conditions[value] for value in outer if conditions[value] is not None}
    prior_profiles = {(metadata[value]["smiles"], conditions[value]) for value in labeled}
    new_conditions = sum(molecule in prev and conditions[value] is not None and
                         (molecule, conditions[value]) not in prior_profiles for value, molecule in zip(selected, selected_mols))
    condition_pairs, _ = compute_condition_metrics(selected, labeled, metadata, return_examples=0)
    similarities = [DataStructs.TanimotoSimilarity(fingerprints[left], fingerprints[right])
                    for left, right in combinations(selected_mols, 2)]
    return {
        "unique_batch_molecules": len(acquired), "unique_batch_conditions": len({conditions[value] for value in selected} - {None}),
        "new_molecule_fraction": sum(value not in prev for value in selected_mols) / len(selected),
        "known_molecule_new_condition_fraction": new_conditions / len(selected),
        "molecular_coverage_before": len(prev) / len(outer_mols),
        "molecular_coverage_after": len(prev | acquired) / len(outer_mols),
        "condition_coverage_before": len(conditions_before) / len(conditions_outer),
        "condition_coverage_after": len(conditions_after) / len(conditions_outer),
        "within_batch_repeat_molecule_pair_fraction": sum(left == right for left, right in combinations(selected_mols, 2)) / len(similarities),
        "within_batch_mean_morgan_tanimoto": float(np.mean(similarities)),
        **condition_pairs,
    }


def signal_metrics(artifacts, method, labeled_count, pool_ids, selected):
    result = {}
    selected_positions = np.asarray([pool_ids.index(value) for value in selected])
    if method == "hybrid":
        shortlist = pd.read_csv(artifacts / "shortlist.csv", dtype={"sample_id": str})
        distribution(result, "shortlist_uncertainty", shortlist.uncertainty_score)
        accepted = shortlist[shortlist.sample_id.isin(selected)]
        require(len(accepted) == 32, "hybrid selection is not contained in the shortlist")
        distribution(result, "selected_uncertainty", accepted.uncertainty_score)
        with np.load(artifacts / "current_representations.npz", allow_pickle=False) as table:
            features = table["features"]
        require(features.shape == (labeled_count + len(pool_ids), 128), "misaligned hybrid features")
        distances = _squared_distances(features[labeled_count:], features[:labeled_count]).min(axis=1)
        distribution(result, "pool_latent_nearest_l_squared_distance", distances)
        distribution(result, "selected_latent_nearest_l_squared_distance", distances[selected_positions])
    elif method == "center_width_lcmd":
        with np.load(artifacts / "current_center_width_gradient_features.npz", allow_pickle=False) as table:
            features = table["features"]
        require(features.shape == (labeled_count + len(pool_ids), 512), "misaligned CW-LCMD features")
        norms = np.linalg.norm(features[labeled_count:].astype(np.float64), axis=1)
        distribution(result, "pool_cw_sketch_norm", norms)
        distribution(result, "selected_cw_sketch_norm", norms[selected_positions])
        trace = pd.read_csv(artifacts / "lcmd_trace.csv")
        distribution(result, "selected_cw_nearest_center_squared_distance",
                     trace.nearest_center_sq_distance_before_selection)
    return result


def round_cost(directory, record):
    model = read_json(directory / "model/fit_audit.json")
    artifacts = directory / "acquisition_artifacts"
    training_seconds = float(model["training_seconds"])
    costs = {"round_seconds": float(record["elapsed_seconds"]), "main_fit_seconds": training_seconds,
             "main_epochs": int(model["epochs_run"]), "aux_fit_seconds": 0.0, "aux_epochs": 0}
    if (artifacts / "contract.json").exists():
        acquisition = read_json(artifacts / "contract.json")
        timing_path = directory / "acquisition_timing.json"
        if timing_path.is_file():
            costs["acquisition_block_seconds"] = read_json(timing_path)["seconds_including_auxiliary_fits"]
        for name in ("gradient_extraction_seconds", "feature_extraction_seconds", "selector_seconds"):
            if name in acquisition.get("metadata", {}):
                costs[name] = acquisition["metadata"][name]
        for audit in sorted(artifacts.glob("ensemble_member_*/fit_audit.json")):
            value = read_json(audit)
            costs["aux_fit_seconds"] += value["training_seconds"]
            costs["aux_epochs"] += value["epochs_run"]
        if "acquisition_block_seconds" in costs:
            costs["acquisition_non_fit_seconds"] = max(0.0, costs["acquisition_block_seconds"] - costs["aux_fit_seconds"])
    timing = directory / "model/timing.json"
    if timing.is_file():
        observed = read_json(timing)
        for key in ("training_validation_checkpoint_seconds", "peak_allocated_cuda_bytes", "peak_reserved_cuda_bytes"):
            costs[key] = observed[key]
        epoch_times = observed["epoch_seconds_through_validation"]
        if len(epoch_times) > 1:
            costs["main_warm_epoch_seconds_median"] = float(np.median(epoch_times[1:]))
    return costs


def gpu_samples(root):
    frames = []
    for path in sorted((root / "jobs").glob("*/gpu.csv")):
        try:
            frame = pd.read_csv(path, header=None, names=["timestamp", "gpu_index", "utilization_pct", "memory_used_mib"],
                                skipinitialspace=True)
        except pd.errors.EmptyDataError:
            continue
        frame["run_id"] = path.parent.name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def queue_attempts(root):
    path = root / "queue.json"
    if not path.is_file():
        return []
    current_time = datetime.now(timezone.utc)
    attempts = []
    for task in read_json(path)["tasks"]:
        for index, attempt in enumerate(task["attempts"], 1):
            start = datetime.fromisoformat(attempt["started"])
            finished = attempt.get("finished")
            stop = datetime.fromisoformat(finished) if finished else (
                current_time if attempt["state"] in ("starting", "running") else None)
            # A recovered attempt without a recorded finish has unmeasured duration.
            attempts.append({"run_id": task["name"], "method": task["method"], "seed": task["seed"],
                             "qualification": task["qualification"], "attempt": index,
                             "gpu": attempt["gpu"], "state": attempt["state"], "exit_code": attempt.get("exit_code"),
                             "started": attempt["started"], "finished": finished,
                             "elapsed_to_snapshot_seconds": None if stop is None else (stop - start).total_seconds()})
    return attempts


def work_summary(cost_frame, progress, rate, gpu_count, attempts):
    rows = []
    for method in METHODS:
        observed = cost_frame[cost_frame.method.eq(method)]
        if observed.empty:
            continue
        # Each budget is replicated across five seeds. Use its observed mean
        # when available and the method's pooled mean for missing budgets.
        extrapolated = 0.0
        future_rounds = 0
        missing_budget_measurements = 0
        mean = float(observed.round_seconds.mean())
        for budget in BUDGETS:
            sample = observed[observed.budget.eq(budget)].round_seconds
            remaining = len(SEEDS) - len(sample)
            future_rounds += remaining
            if sample.empty:
                missing_budget_measurements += remaining
            extrapolated += remaining * (mean if sample.empty else float(sample.mean()))
        rows.append({"method": method, "rounds_measured": len(observed), "rounds_remaining": future_rounds,
                     "measured_round_seconds_sum": float(observed.round_seconds.sum()),
                     "measured_main_fit_seconds_sum": float(observed.main_fit_seconds.sum()),
                     "measured_aux_fit_seconds_sum": float(observed.aux_fit_seconds.sum()),
                     "extrapolated_future_worker_seconds": extrapolated,
                     "future_rounds_without_same_budget_measurement": missing_budget_measurements})
    total = None
    if len(rows) == len(METHODS):
        remaining = sum(row["extrapolated_future_worker_seconds"] for row in rows)
        total = {"future_two_slot_ideal_instance_hours": remaining / gpu_count / 3600,
                 "future_ideal_instance_cost_cny": remaining / gpu_count / 3600 * rate}
    combined = None
    if attempts:
        first = min(datetime.fromisoformat(row["started"]) for row in attempts)
        ends = [datetime.fromisoformat(row["started"]).timestamp() + row["elapsed_to_snapshot_seconds"]
                for row in attempts if row["elapsed_to_snapshot_seconds"] is not None]
        if ends and max(ends) > first.timestamp():
            hours = (max(ends) - first.timestamp()) / 3600
            epochs = int(cost_frame.main_epochs.sum() + cost_frame.aux_epochs.sum())
            combined = {"elapsed_calendar_hours_since_first_attempt": hours,
                        "sealed_training_epochs_per_elapsed_hour": epochs / hours,
                        "basis": "first formal or qualification attempt to last observed attempt; includes any lease gaps"}
    return {"instance_price_cny_per_hour": rate, "gpu_slots": gpu_count, "per_method": rows, "projection": total,
            "observed_combined_throughput": combined,
            "completed_rounds": int(sum(row["sealed_points"] for row in progress)),
            "total_rounds": len(METHODS) * len(SEEDS) * len(BUDGETS),
            "projection_basis": "observed mean round time per method/budget; fallback to same method mean",
            "projection_excludes": "restarts, scheduler idle/tail effects and unmeasured setup"}


def write_results(frame, output):
    atomic_csv(frame, output / "learning_curves.csv")
    atomic_csv(grouped_statistics(frame, ["split", "method", "budget"], METRICS), output / "curve_mean_sd.csv")
    atomic_csv(frame[frame.budget.eq(BUDGETS[-1])], output / "endpoint_metrics.csv")
    paired = paired_rows(frame, ["split", "seed", "budget"], METRICS)
    atomic_csv(paired, output / "paired_budget_differences.csv")
    differences = [f"delta_{name}" for name in METRICS]
    atomic_csv(grouped_statistics(paired, ["split", "method_a", "method_b", "budget"], differences),
               output / "paired_budget_mean_sd.csv")
    areas, targets = curve_summary(frame)
    if not areas.empty:
        atomic_csv(areas, output / "aulc_by_seed.csv")
        atomic_csv(grouped_statistics(areas, ["split", "method", "window"], ("normalized_aulc",)),
                   output / "aulc_mean_sd.csv")
        paired_areas = paired_rows(areas, ["split", "seed", "window"], ("normalized_aulc",))
        atomic_csv(paired_areas, output / "paired_aulc_differences.csv")
        atomic_csv(grouped_statistics(paired_areas, ["split", "method_a", "method_b", "window"],
                                      ("delta_normalized_aulc",)), output / "paired_aulc_mean_sd.csv")
    if not targets.empty:
        atomic_csv(targets, output / "labels_to_random_endpoint.csv")
    write_plot(frame, output)
    return areas, targets


def write_plot(frame, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    splits = tuple(frame.split.unique())
    figure, axes = plt.subplots(1, len(splits), squeeze=False, figsize=(6.4 * len(splits), 4.4))
    color = {"random": "#4f6478", "hybrid": "#b64b2c", "center_width_lcmd": "#14766d"}
    text = {"random": "Random", "hybrid": "Hybrid32", "center_width_lcmd": "CW-LCMD"}
    for axis, split in zip(axes[0], splits):
        panel = frame[frame.split.eq(split)]
        for method, rows in panel.groupby("method", sort=True):
            values = rows.groupby("budget").combined_normalized_rmse.agg(["mean", "std"])
            axis.plot(values.index, values["mean"], label=text[method], color=color[method])
            spread = values["std"].fillna(0)
            axis.fill_between(values.index, values["mean"] - spread, values["mean"] + spread,
                              alpha=.13, color=color[method])
        axis.set_title(split.capitalize())
        axis.set_xlabel("Active labels")
        axis.set_ylabel("Combined normalized RMSE")
        axis.grid(alpha=.2)
    axes[0][0].legend(title="Mean ± sample SD")
    figure.tight_layout()
    figure.savefig(output / "learning_curves.png", dpi=180)
    plt.close(figure)


def write_report(output, status, progress, areas, targets, measured_cost):
    lines = [
        "# 4g Row-level CUDA 主动学习",
        "",
        f"当前封存 {status['sealed_points']}/{status['expected_points']} 个预算点。",
        "版本、数据、GPU 分配、每轮状态、指标与选样原始数据见同目录 CSV 和对应轨迹。",
        "",
        "| 方法 | 已启动轨迹 | 已完成轨迹 | 已封存预算点 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        rows = [row for row in progress if row["method"] == method]
        lines.append(f"| {method} | {sum(row['run_output'] is not None for row in rows)} | "
                     f"{sum(row['trajectory_complete'] for row in rows)} | {sum(row['sealed_points'] for row in rows)} |")
    lines.extend(("", f"测试真值读取次数为 {status['test_truth_reveal_calls']}。全局封存校验覆盖 15 条完整轨迹后可读取测试指标。",
                  "", "## AULC 与标签效率", "",
                  "AULC 为预算轴上的梯形积分，除以实际预算跨度得到区间平均 NRMSE。早、中、晚段边界为 L333、L717、L1101、L1485。",
                  "等误差标签数采用同 seed 的 Random L1485 NRMSE 作为阈值，在相邻预算点内线性插值。未达到视为右删失。",
                  "V1、V2 分别报告 RMSE、MAE、R² 和固定 L0 标准差归一化的 NRMSE。综合 RMSE 取两端点 RMSE 的二次平均，综合 MAE 和 R² 取算术平均。"))
    if not areas.empty:
        full = areas[areas.window.eq("full")]
        if not full.empty:
            pairs = paired_rows(full, ["split", "seed", "window"], ("normalized_aulc",))
            for (split, left, right), group in pairs.groupby(["split", "method_a", "method_b"]):
                values = group.delta_normalized_aulc
                spread = f"，样本标准差 {values.std():.6f}" if len(values) > 1 else ""
                lines.append(f"- {split} 上 {left} 相对 {right} 的全程配对 AULC 差为 "
                             f"{values.mean():+.6f}{spread}，配对 seed 数 {len(values)}。")
    if not targets.empty:
        for (split, method), groups in targets.groupby(["split", "method"]):
            lines.append(f"- {split} 的 {method} 有 {groups.reached.sum()}/{len(groups)} 个 seed 达到配对误差阈值。")
    lines.extend(("", "学习曲线和配对差异均报告样本标准差。五 seed 的均值差异仅作描述性估计。",
                  "", "## 选样诊断", "",
                  "覆盖率的分母为同 seed 初始外训练候选范围。单因素来自同分子五项记录条件恰有一项不同的配对。"
                  "批内冗余以重复分子配对比例、精确条件重复及 Morgan 指纹 Tanimoto 相似度描述。",
                  "Hybrid32 保存入选短名单及其不确定性，报告短名单和最终选中项的信号分布，以及原始池在 128 维空间到当前标签集最近距离。"
                  "CW-LCMD 报告池和入选项的梯度草图范数及选中时的最近中心平方距离。"))
    if measured_cost:
        lines.extend(("", "## 计算成本", "",
                      "队列 attempt 记录实际起止时间，逐轮成本取封存训练和采集记录。预测剩余成本使用已测同预算或同方法的平均轮时。"))
        projected = measured_cost["projection"]
        if projected:
            lines.append(f"按已测轮时外推理想剩余实例时间为 {projected['future_two_slot_ideal_instance_hours']:.2f} 小时，"
                         f"按当前费率估计 {projected['future_ideal_instance_cost_cny']:.2f} 元。")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")


def collect(args):
    runs = discover_runs(args.runs)
    method_directory = {key: run["method"] for key, (_, run) in runs.items()}
    rounds = {key: list(sealed_rounds(path, method_directory[key])) for key, (path, _) in runs.items()}
    partitions = {seed: seq._partition(seed) for seed in SEEDS}
    if args.test:
        require(len(runs) == len(METHODS) * len(SEEDS) and all(len(values) == len(BUDGETS) for values in rounds.values()),
                "test evaluation requires 15 completed 37-point trajectories")

    args.output.mkdir(parents=True, exist_ok=False)
    if args.test:
        verify_global_freeze(runs, rounds, partitions, args.output)
    progress, metrics, costs, diagnostics, access = [], [], [], [], []
    states = {}
    metadata = molecule_metadata() if any(rounds.values()) and not args.skip_diagnostics else None
    for method in METHODS:
        for seed in SEEDS:
            key = (method, seed)
            sealed = rounds.get(key, [])
            latest_budget = BUDGETS[len(sealed) - 1] if sealed else None
            progress.append({"method": method, "seed": seed, "sealed_points": len(sealed),
                             "latest_budget": latest_budget, "trajectory_complete": len(sealed) == len(BUDGETS),
                             "run_output": str(runs[key][0]) if key in runs else None})
            if not sealed:
                continue
            output_path, _ = runs[key]
            scales = read_json(output_path / "rounds/context.json")["contract"]["preprocessing"]["target_scales"]
            split = partitions[seed]
            outer = split.loc[split.role.isin(["l0", "u0"]), "sample_id"].astype(str).tolist()
            if args.test:
                test_ids = split.loc[split.role.eq("test"), "sample_id"].astype(str).tolist()
                selected = labeled_ids(sealed[-1][1], "labeled_ids.npy")[BUDGETS[0]:]
                store = RestrictedLabelStore(seq.SOURCE_DATA, split)
                store.freeze_acquisitions(selected)
                store.freeze_predictions()
                truth = store.reveal(test_ids, "final_test_evaluation")
                access.extend({"method": method, "seed": seed, **row} for row in store.audit)
            for index, round_dir, contract in sealed:
                row = {"method": method, "seed": seed, "round": index, "budget": BUDGETS[index]}
                fit = read_json(round_dir / "model/fit_audit.json")
                metrics.append({**row, "split": "validation", **validation_metrics(round_dir, fit, scales)})
                if args.test:
                    metrics.append({**row, "split": "test", **test_metrics(round_dir, test_ids, truth, scales)})
                costs.append({**row, **round_cost(round_dir, contract)})
                if metadata and index < len(BUDGETS) - 1:
                    labeled = labeled_ids(round_dir, "labeled_ids.npy")
                    pool = labeled_ids(round_dir, "unlabeled_ids.npy")
                    artifacts = round_dir / "acquisition_artifacts"
                    picked = selection_ids(artifacts, "selected_next_batch.csv")
                    states[key + (index,)] = (set(picked), set(labeled))
                    diagnostics.append({**row, "acquires_to_budget": BUDGETS[index + 1],
                                        **batch_metrics(*metadata, outer, labeled, picked),
                                        **signal_metrics(artifacts, method, len(labeled), pool, picked)})

    atomic_csv(pd.DataFrame(progress), args.output / "trajectory_progress.csv")
    if access:
        atomic_csv(pd.DataFrame(access), args.output / "test_label_access.csv")
    areas = targets = pd.DataFrame()
    if metrics:
        areas, targets = write_results(pd.DataFrame(metrics), args.output)
    attempts = queue_attempts(args.runs)
    if attempts:
        atomic_csv(pd.DataFrame(attempts), args.output / "queue_attempts.csv")
    measured_cost = None
    if costs:
        cost_frame = pd.DataFrame(costs)
        atomic_csv(cost_frame, args.output / "round_cost.csv")
        atomic_csv(cost_frame.groupby(["method", "seed"]).agg(
            rounds_measured=("round", "count"), cumulative_round_seconds=("round_seconds", "sum"),
            cumulative_main_fit_seconds=("main_fit_seconds", "sum"), cumulative_aux_fit_seconds=("aux_fit_seconds", "sum"),
            epochs_total=("main_epochs", "sum"), auxiliary_epochs_total=("aux_epochs", "sum")).reset_index(),
            args.output / "trajectory_cost.csv")
        measured_cost = work_summary(cost_frame, progress, args.rate, args.gpu_count, attempts)
        atomic_json(args.output / "cost_projection.json", measured_cost)
    if diagnostics:
        atomic_csv(pd.DataFrame(diagnostics), args.output / "batch_diagnostics.csv")
        overlaps = []
        for seed in SEEDS:
            for index in range(len(BUDGETS) - 1):
                for left, right in PAIRS:
                    a, b = states.get((left, seed, index)), states.get((right, seed, index))
                    if a is None or b is None:
                        continue
                    overlaps.append({"seed": seed, "round": index, "budget": BUDGETS[index],
                                     "method_a": left, "method_b": right, "selected_overlap_count": len(a[0] & b[0]),
                                     "selected_jaccard": len(a[0] & b[0]) / len(a[0] | b[0]),
                                     "labeled_jaccard": len(a[1] & b[1]) / len(a[1] | b[1])})
        if overlaps:
            atomic_csv(pd.DataFrame(overlaps), args.output / "selection_overlaps.csv")
    gpu = gpu_samples(args.runs)
    if not gpu.empty:
        atomic_csv(gpu, args.output / "gpu_samples.csv")
        atomic_csv(gpu.groupby(["run_id", "gpu_index"]).agg(
            samples=("utilization_pct", "count"), utilization_pct_mean=("utilization_pct", "mean"),
            utilization_pct_peak=("utilization_pct", "max"), memory_used_mib_peak=("memory_used_mib", "max")
        ).reset_index(), args.output / "gpu_summary.csv")

    status = {"formal_trajectories_found": len(runs), "sealed_points": sum(map(len, rounds.values())),
              "expected_trajectories": len(METHODS) * len(SEEDS), "expected_points": len(METHODS) * len(SEEDS) * len(BUDGETS),
              "test_truth_reveal_calls": len(access)}
    atomic_json(args.output / "analysis_status.json", status)
    write_report(args.output, status, progress, areas, targets, measured_cost)
    print(json.dumps(status))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="formal study root that contains trajectories/ and jobs/")
    parser.add_argument("--output", type=Path, required=True, help="a fresh analysis directory")
    parser.add_argument("--test", action="store_true", help="verify the complete global seal and evaluate on test once frozen")
    parser.add_argument("--skip-diagnostics", action="store_true", help="produce a faster progress-only snapshot")
    parser.add_argument("--rate", type=float, default=6.0, help="instance rate in CNY per hour")
    parser.add_argument("--gpu-count", type=int, default=2, help="parallel GPU slots for cost projection")
    args = parser.parse_args()
    if not args.runs.is_dir() or args.rate < 0 or args.gpu_count < 1:
        parser.error("provide an existing study root, a nonnegative instance rate, and positive GPU slot count")
    collect(args)


if __name__ == "__main__":
    main()
