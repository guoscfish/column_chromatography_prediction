"""Assess already sealed initial PureLLM and baseline batches on each shared CUDA state."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tarfile
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from .audit_archived_cuda import ARCHIVES, METHODS, ROOT, SEEDS, STUDY
from .audit_archived_cuda import csv_rows, require, sha, sha_file, stable, write_csv
from .emcm import emcm_mse
from .numerical_selectors import fixed_chemical_distances, latent_distances
from .posterior import ensemble_factors, fixed_rms_gradient_blocks, gradient_posterior_factors, posterior_ivr, qbc_scores

CONDITIONS = ("EA_fraction", "V/ul", "Volume of loading solvent/ul", "Flow mL/min", "loading solvent")
PHYSICAL_KEYS = ("canonical_smiles", "CAS", "column_specs", "Purity", "Density g/ml", *CONDITIONS)
FEATURE_COLUMNS = set(PHYSICAL_KEYS) - {"EA_fraction"} | {"sample_id", "PE/EA"}
EXPORT = "reports/purellm_a7_stage_20261126"
CONFIG = json.loads((STUDY / "FROZEN_CONFIG.json").read_text())
ARMS = ("purellm", *METHODS)
NOISE = np.asarray(CONFIG["acquisition"]["observation_noise_standardized"])
RISK = CONFIG["acquisition"]["endpoint_weights_on_standardized_q50"]


def git_data(name):
    commit = CONFIG["purellm_export_commit"]
    return subprocess.run(
        ["git", "show", f"{commit}:{EXPORT}/{name}"], cwd=ROOT, check=True, capture_output=True
    ).stdout


def numeric_export(manifest):
    metadata = manifest["validation_curves"]
    raw = git_data(metadata["filename"])
    require(sha(raw) == metadata["sha256"], "PureLLM validation export checksum")
    return {(int(row["seed"]), int(row["active_labels"])): row for row in csv_rows(raw)}


def accepted_batch(seed, manifest, receipt, baseline, split_hash, export_curves):
    metadata, = [item for item in manifest["accepted_selections"]
                 if item["filename"] == f"selections/seed_{seed}_accepted_rounds.jsonl"]
    raw = git_data(metadata["filename"])
    require(sha(raw) == metadata["sha256"], f"PureLLM {seed}: accepted archive checksum")
    records = (json.loads(line) for line in raw.splitlines())
    initial, = [record for record in records if record["round"] == 0]
    ordered = [row["frozen_candidate_id"] for row in initial["ordered_choices"]]
    require(initial["seed"] == seed and initial["labels_before"] == 333 and initial["labels_after"] == 365
            and [choice["rank"] for choice in initial["ordered_choices"]] == list(range(1, 33))
            and stable(ordered) == initial["provenance"]["ordered_frozen_ids_sha256"]
            and initial["provenance"]["split_sha256"] == split_hash, f"PureLLM {seed}: order/split")
    before = export_curves[seed, 333]
    after = export_curves[seed, 365]
    require(before["checkpoint_sha256"] == initial["previous_checkpoint_sha256"]
            == receipt["source_checkpoint_sha256"] == baseline["shared_checkpoint_sha256"]
            and baseline["baseline_sources"]["random"]["checkpoint_state_sha256"]
            == receipt["source_checkpoint_state_hash"]
            and after["checkpoint_sha256"] == initial["checkpoint_sha256"]
            and float(after["validation_nrmse_combined"]) == initial["validation_metrics"]["combined_normalized_rmse"]
            and after["split_sha256"] == before["split_sha256"] == split_hash,
            f"PureLLM {seed}: checkpoint/validation parent binding")
    return ordered, float(before["validation_nrmse_combined"]), float(after["validation_nrmse_combined"]), sha(raw)


def baseline_batch(method, seed, anchor):
    run_id = f"{method}-{seed}"
    prefix = f"raw_results/trajectories/{run_id}/rounds/{method}/round_00/"
    with tarfile.open(ARCHIVES / f"{run_id}.tar.gz") as archive:
        record = json.loads(archive.extractfile(prefix + "contract.json").read())
        selected = archive.extractfile(prefix + "acquisition_artifacts/selected_next_batch.csv").read()
    require(sha(selected) == record["files"]["acquisition_artifacts/selected_next_batch.csv"]
            and stable(record) == anchor["round_contract_hash"], f"{run_id}: acquisition evidence hash")
    return [row["sample_id"] for row in csv_rows(selected)], sha(selected)


def load_capture(directory, anchor, frame):
    receipt = json.loads((directory / "receipt.json").read_text())
    arrays_path = directory / "arrays.npz"
    require(sha_file(arrays_path) == receipt["arrays_sha256"], f"{directory}: capture checksum")
    for key, expected in {
        "source_receipt_hash": "round_contract_hash", "source_checkpoint_sha256": "checkpoint_sha256",
        "source_checkpoint_state_hash": "checkpoint_state_hash", "L_t_ids_hash": "L_ids_hash",
        "U_t_ids_hash": "U_ids_hash", "ordered_L_t_hash": "ordered_L_hash", "ordered_U_t_hash": "ordered_U_hash",
        "source_data_sha256": "data_sha256", "graph_cache_sha256": "graph_cache_sha256",
        "sequential_code_hash": "code_hash",
    }.items():
        require(receipt[key] == anchor[expected], f"{directory}: historical state field {key}")
    require(receipt["test_truth_access_count"] == 0 and receipt["source_round"] == 0, f"{directory}: labels")
    with np.load(arrays_path, allow_pickle=False) as stored:
        arrays = dict(stored)
    for array, field in (("labeled", "ordered_L_hash"), ("pool", "ordered_U_hash")):
        require(stable(frame.iloc[arrays[array]].sample_id.tolist()) == anchor[field],
                f"{directory}: {array} canonical order")
    require(stable(sorted(frame.iloc[arrays["validation"]].sample_id)) == anchor["validation_ids_hash"],
            f"{directory}: validation IDs")
    require(arrays["predictions"].shape == (3, 3413, 6) and arrays["latent"].shape == (3330, 128),
            f"{directory}: K3 or latent shape")
    return receipt, arrays


def strict_pairs(frame):
    """Group by every fixed recorded condition, then count all differing levels."""
    for axis in CONDITIONS:
        keys = [column for column in PHYSICAL_KEYS if column != axis]
        for _, group in frame.groupby(keys, sort=False, dropna=False):
            # Physically incomplete contexts are not strict comparisons.
            levels = [level.index.tolist() for _, level in group.groupby(axis, sort=True, dropna=True)]
            for left, right in combinations(levels, 2):
                yield axis, left, right


def geometry_pairs(frame, labeled, selected):
    combined = frame.iloc[np.r_[labeled, selected]].dropna(subset=list(PHYSICAL_KEYS))
    acquired = set(selected)
    per_axis = {axis: dict(batch_to_L_pairs=0, batch_internal_pairs=0, rows_with_pair=set())
                for axis in CONDITIONS}
    for axis, left, right in strict_pairs(combined):
        row = per_axis[axis]
        for i, j in product(left, right):
            if i in acquired and j in acquired:
                row["batch_internal_pairs"] += 1
                row["rows_with_pair"].update((i, j))
            elif i in acquired or j in acquired:
                row["batch_to_L_pairs"] += 1
                row["rows_with_pair"].add(i if i in acquired else j)
    return [{"axis": axis, **{**row, "rows_with_pair": len(row["rows_with_pair"])}}
            for axis, row in per_axis.items()]


def validation_response(frame, validation, truth, predicted):
    validation_frame = frame.iloc[validation].dropna(subset=list(PHYSICAL_KEYS))
    position = {row: i for i, row in enumerate(validation)}
    per_axis = {axis: [] for axis in CONDITIONS}
    for axis, left, right in strict_pairs(validation_frame):
        first = [position[i] for i in left]
        last = [position[i] for i in right]
        per_axis[axis].append((truth[last].mean(0) - truth[first].mean(0),
                               predicted[last].mean(0) - predicted[first].mean(0)))
    rows = []
    for axis, values in per_axis.items():
        for endpoint in range(2):
            actual = np.array([t[endpoint] for t, _ in values])
            estimate = np.array([p[endpoint] for _, p in values])
            actionable = np.abs(actual) >= 0.1
            magnitude = np.abs(actual).mean() if len(values) else 0
            rows.append({
                "axis": axis, "endpoint": f"V{endpoint + 1}", "strict_level_pairs": len(values),
                "true_change_at_least_0p1ml": actionable.sum(),
                "sign_accuracy_0p1ml": float(np.mean(np.sign(actual[actionable]) == np.sign(estimate[actionable])))
                if actionable.any() else None,
                "direction_confirmed_at_least_0p1ml": float(np.mean(
                    (np.sign(actual[actionable]) == np.sign(estimate[actionable]))
                    & (np.abs(estimate[actionable]) >= 0.1)
                )) if actionable.any() else None,
                "near_flat_prediction_fraction": float(np.mean(np.abs(estimate[actionable]) < 0.1))
                if actionable.any() else None,
                "difference_mae_ml": float(np.abs(actual - estimate).mean()) if len(values) else None,
                "mean_abs_predicted_over_mean_abs_actual": float(np.abs(estimate).mean() / magnitude)
                if magnitude else None,
            })
    return rows


def score_batch(pos, qbc, candidates, standardized, latent, chemical, n_labeled, gradient_factors, emcm_scores):
    p = np.asarray(pos, dtype=int)
    selected = n_labeled + p
    n_pool = len(qbc)
    values = {"mean_qbc": float(qbc[p].mean()),
              "mean_qbc_pool_percentile": float((rankdata(qbc)[p] / n_pool).mean()),
              "mean_main_prediction_magnitude": float(np.linalg.norm(standardized[0, p], axis=1).mean())}
    for name, distance in (("latent", latent), ("fixed", chemical)):
        base = distance[n_labeled:, :n_labeled].min(axis=1)
        after = np.minimum(base, distance[n_labeled:, selected].min(axis=1))
        values[f"{name}_batch_nearest_L_mean"] = float(base[p].mean())
        values[f"{name}_reference_coverage_gain_fraction"] = float(1 - after.mean() / base.mean())
    result = posterior_ivr(candidates, candidates, observation_noise=NOISE, risk_weights=RISK,
                           selected_candidate_positions=p)["audit"]
    values["ensemble_ivr_relative_risk_reduction"] = 1 - result["final_risk"] / result["initial_risk"]
    values["gradient_ivr_relative_risk_reduction"] = None
    values["emcm_mse_mean_norm"] = None
    if gradient_factors is not None:
        gradient_risk = posterior_ivr(
            gradient_factors, gradient_factors, observation_noise=NOISE, risk_weights=RISK,
            selected_candidate_positions=p,
        )["audit"]
        values["gradient_ivr_relative_risk_reduction"] = (
            1 - gradient_risk["final_risk"] / gradient_risk["initial_risk"]
        )
        values["emcm_mse_mean_norm"] = float(emcm_scores[p].mean())
    return values


def correlation_rows(rows):
    scores = ["mean_qbc", "mean_main_prediction_magnitude", "latent_reference_coverage_gain_fraction",
              "fixed_reference_coverage_gain_fraction", "ensemble_ivr_relative_risk_reduction",
              "gradient_ivr_relative_risk_reduction", "emcm_mse_mean_norm"]
    out = []
    for key in scores:
        by_seed = []
        for seed in SEEDS:
            block = [row for row in rows if row["seed"] == seed and row[key] is not None]
            value = None
            if (len(block) >= 3 and len({row[key] for row in block}) > 1
                    and len({row["validation_nrmse_gain"] for row in block}) > 1):
                value = float(spearmanr([r[key] for r in block], [r["validation_nrmse_gain"] for r in block]).statistic)
                by_seed.append(value)
            out.append({"signal": key, "seed": seed, "n": len(block), "spearman_against_actual_validation_gain": value})
        out.append({"signal": key, "seed": "median_of_seeds", "n": len(by_seed),
                    "spearman_against_actual_validation_gain": float(np.median(by_seed)) if by_seed else None})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--gradient-capture", type=Path, help="Optional full-pool gradient capture from capture_frozen.")
    parser.add_argument("--output", type=Path, default=STUDY / "purellm_l333")
    args = parser.parse_args()
    history = STUDY / "historical_cuda"
    anchors = {(r["method"], int(r["seed"])): r for r in csv_rows((history / "anchor_bindings.csv").read_bytes())
               if r["budget"] == "333"}
    historical_curve = {(r["method"], int(r["seed"]), int(r["budget"])): r
                        for r in csv_rows((history / "stage_a_validation_points.csv").read_bytes())}
    manifest_bytes = git_data("purellm_export_manifest.json")
    manifest = json.loads(manifest_bytes)
    export_curves = numeric_export(manifest)
    published_anchors = json.loads(git_data("paired_l333_anchor_receipts.json"))["paired_l333_by_seed"]
    source_path = ROOT / "experiments/e0_4g_baseline/canonical_4g.csv"
    require(sha_file(source_path) == CONFIG["source_sha256"], "4g chemical covariate source")
    frame = pd.read_csv(source_path, usecols=lambda col: col in FEATURE_COLUMNS, dtype={"sample_id": str})
    ratio = frame["PE/EA"].str.split("/", expand=True).to_numpy(float)
    frame["EA_fraction"] = ratio[:, 1] / ratio.sum(axis=1)
    rows, geometry, local_response, gradients_present = [], [], [], []
    for seed in SEEDS:
        anchor = anchors["random", seed]
        directory = args.capture / f"seed_{seed}_round_00"
        receipt, arrays = load_capture(directory, anchor, frame)
        split_path = ROOT / f"studies/active_learning/qgeognn_v2_row_sequential_b32/splits/row_seed_{seed}.csv"
        split_hash = sha_file(split_path)
        n_labeled, n_pool = len(arrays["labeled"]), len(arrays["pool"])
        l, u = arrays["labeled"], arrays["pool"]
        lookup = {sample_id: p for p, sample_id in enumerate(frame.iloc[u].sample_id)}
        scales = [float(anchor[f"{target}_scale"]) for target in ("V1", "V2")]
        standardized = arrays["predictions"][:, :n_pool, [1, 4]].astype(float) / scales
        candidates = ensemble_factors(standardized)
        qbc = qbc_scores(candidates, risk_weights=RISK)
        latent = latent_distances([arrays["latent"]])
        chemistry = fixed_chemical_distances(frame.iloc[np.r_[l, u]], n_labeled)
        grad = arrays.get("gradient_sketch")
        if args.gradient_capture is not None:
            _, other = load_capture(args.gradient_capture / directory.name, anchor, frame)
            grad = other["gradient_sketch"]
        gradient_factors = emcm_scores = None
        if grad is not None:
            grad = np.asarray(grad, dtype=float) / np.array(scales)[None, :, None]
            gradient_blocks, _ = fixed_rms_gradient_blocks(grad, grad[n_labeled:])
            gradient_factors = gradient_posterior_factors(
                gradient_blocks[n_labeled:], gradient_blocks[:n_labeled],
                prior_precision=CONFIG["acquisition"]["gradient"]["prior_precision"],
                observation_noise=NOISE,
            )
            emcm_scores = emcm_mse(standardized[0], grad[n_labeled:], standardized,
                                  risk_weights=RISK)["initial_scores"]
            gradients_present.append(seed)
        before = float(historical_curve["random", seed, 333]["combined_normalized_rmse"])
        batch_by_arm = {
            method: (*baseline_batch(method, seed, anchors[method, seed]),
                     float(historical_curve[method, seed, 365]["combined_normalized_rmse"]))
            for method in METHODS
        }
        accepted, a7_before, a7_after, a7_digest = accepted_batch(
            seed, manifest, receipt, published_anchors[str(seed)], split_hash, export_curves,
        )
        require(math.isclose(before, a7_before, abs_tol=1e-13), f"PureLLM {seed}: shared validation anchor")
        batch_by_arm["purellm"] = accepted, a7_digest, a7_after
        for method in ARMS:
            selected, digest, after = batch_by_arm[method]
            require(len(set(selected)) == len(selected) == 32 and set(selected) <= lookup.keys(),
                    f"{method} {seed}: accepted B32 within shared U")
            pos = [lookup[sample_id] for sample_id in selected]
            picked = u[pos]
            mols = set(frame.iloc[picked].canonical_smiles)
            observed_mols = set(frame.iloc[l].canonical_smiles)
            purellm_overlap = len(set(selected) & set(accepted))
            rows.append({"seed": seed, "method": method, "checkpoint_sha256": anchor["checkpoint_sha256"],
                         "L_ids_hash": anchor["L_ids_hash"], "U_ids_hash": anchor["U_ids_hash"],
                         "selection_source_sha256": digest, "ordered_ids_sha256": stable(selected),
                         "distinct_molecules": len(mols), "new_molecules": len(mols - observed_mols),
                         "overlap_with_PureLLM_rows": purellm_overlap,
                         **score_batch(pos, qbc, candidates, standardized, latent, chemistry, n_labeled,
                                       gradient_factors, emcm_scores),
                         "validation_nrmse_before": before, "validation_nrmse_after": after,
                         "validation_nrmse_gain": before - after})
            geometry.extend({"seed": seed, "method": method, **r} for r in geometry_pairs(frame, l, picked))
        prediction = arrays["predictions"][0, n_pool:, :][:, [1, 4]]
        local_response.extend({"seed": seed, **r} for r in validation_response(
            frame, arrays["validation"], arrays["validation_truth"], prediction,
        ))
        print(f"Verified and scored seed {seed}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, values in {
        "same_state_batches.csv": rows, "strict_one_factor_selected_geometry.csv": geometry,
        "L333_validation_local_response.csv": local_response, "within_state_signal_gain_associations.csv": correlation_rows(rows),
    }.items():
        write_csv(args.output / name, values)
    (args.output / "receipt.json").write_text(json.dumps({
        "purellm_export_commit": CONFIG["purellm_export_commit"],
        "analysis_code_sha256": sha_file(Path(__file__)), "purellm_manifest_sha256": sha(manifest_bytes),
        "same_checkpoint_and_L_U_seeds": list(SEEDS), "compared_actual_batches": len(rows),
        "gradient_sketch_available_seeds": gradients_present, "new_training": 0,
        "new_label_reveals": 0, "test_truth_reads": 0, "new_paid_api_calls": 0,
        "units": "K3 and both half-weighted standardized q50; ensemble IVR assumes unit observation noise.",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
