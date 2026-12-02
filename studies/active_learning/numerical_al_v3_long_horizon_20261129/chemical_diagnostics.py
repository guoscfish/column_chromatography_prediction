"""Compare label-free Fixed Chemical Coverage at admitted frozen states."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

import matplotlib
import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.lcmd import _squared_distances
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.active_learning_v2.sequential_acquisition import deterministic_random_permutation
from src.qgeognn_al.artifacts import sha256_file

from ..numerical_al_v2_20261127 import audit_purellm as pure
from ..numerical_al_v2_20261127.numerical_selectors import joint_coverage_select
from ..numerical_al_v2_20261127.states import CONFIG, ROOT, STUDY as V2, archive_record
from . import fixed_chemical as chemical

STUDY = Path(__file__).resolve().parent
STAGE_A = V2 / "receipts/a100_stage_a/full"
METHODS = ("random", "hybrid", "cw_lcmd", "gradient_ivr32", "core_set32")
SCALE_ROUNDS = (0, 6, 15, 21)


def verify_state(seed, source_round, labeled, pool, frame):
    receipt = archive_record(seed, "random", f"round_{source_round:02d}/contract.json")
    info = receipt["input"]
    l_ids, u_ids = (frame.iloc[indices].sample_id.tolist() for indices in (labeled, pool))
    if (info["outer_seed"] != seed or info["round"] != source_round
            or info["active_label_count"] != len(labeled) or info["unlabeled_count"] != len(pool)
            or info["L_t_ids_hash"] != ids_hash(l_ids) or info["U_t_ids_hash"] != ids_hash(u_ids)
            or info["ordered_L_t_hash"] != stable_hash(l_ids) or info["ordered_U_t_hash"] != stable_hash(u_ids)
            or info["test_truth_access_count"] or receipt["test_truth_access_count"]):
        raise RuntimeError(f"unadmitted historical Random state {seed} / {source_round}")
    return receipt


def stage_a_batch(seed, method, anchor, points):
    folder = STAGE_A / f"windows/{method}-{seed}"
    path = folder / "round_00/round_receipt.json"
    digest = sha256_file(path)
    receipt = json.loads(path.read_text())
    before, after = (points.loc[(method, seed, budget)] for budget in (333, 365))
    completed = json.loads((folder / "completed.json").read_text())
    reveal = next(row for row in completed["label_access_audit"] if row["purpose"] == "after_acquisition_fit")
    ids = receipt["outgoing_ids"]
    if (digest != before.round_receipt_sha256 or receipt["seed"] != seed or receipt["method"] != method
            or receipt["active_labels"] != 333 or receipt["test_truth_access_count"]
            or receipt["fit"]["checkpoint_sha256"] != anchor["checkpoint_sha256"]
            or receipt["fit"]["checkpoint_state_hash"] != anchor["checkpoint_state_hash"]
            or any(receipt["fit"]["input"][key] != anchor["input"][key] for key in (
                "ordered_L_t_hash", "ordered_U_t_hash", "L_t_ids_hash", "U_t_ids_hash"))
            or reveal["requested_rows"] != 32 or not reveal["acquisitions_frozen"]
            or ids_hash(ids) != reveal["requested_ids_hash"]):
        raise RuntimeError(f"unadmitted Stage A first batch {seed} / {method}")
    return ids, digest, float(before.combined_normalized_rmse), float(after.combined_normalized_rmse)


def load_latent(capture, seed, receipt):
    if capture is None:
        return None, None
    directory = capture / f"seed_{seed}_round_00"
    meta = json.loads((directory / "receipt.json").read_text())
    archive = directory / "arrays.npz"
    digest = sha256_file(archive)
    if (digest != meta["arrays_sha256"] or meta["source_receipt_hash"] != stable_hash(receipt)
            or any(meta[key] != receipt["input"][key] for key in ("ordered_L_t_hash", "ordered_U_t_hash"))
            or meta["test_truth_access_count"]):
        raise RuntimeError(f"unadmitted L333 latent capture for seed {seed}")
    with np.load(archive, allow_pickle=False) as stored:
        latent = stored["latent"]
    if latent.shape != (3330, 128) or not np.isfinite(latent).all():
        raise RuntimeError(f"invalid L333 latent capture for seed {seed}")
    return latent, digest


def radius(distance, n, positions):
    before = distance[n:, :n].min(axis=1)
    after = np.minimum(before, distance[n:, n + positions].min(axis=1))
    return {"mean_radius_before": float(before.mean()), "mean_radius_after": float(after.mean()),
            "max_radius_before": float(before.max()), "max_radius_after": float(after.max())}


def batch_geometry(frame, labeled, picked, positions, distance, latent):
    batch = frame.iloc[picked]
    molecules = set(batch.canonical_smiles)
    observed = set(frame.iloc[labeled].canonical_smiles)
    counts = batch.canonical_smiles.value_counts().to_numpy()
    n = len(labeled)
    block = distance[np.ix_(n + positions, n + positions)]
    pair_distances = block[np.triu_indices(len(positions), k=1)]
    geometry = {
        "distinct_molecules": len(molecules), "new_molecules": len(molecules - observed),
        "cumulative_molecules": len(molecules | observed),
        "distinct_recorded_condition_tuples": len(batch.loc[:, pure.CONDITIONS].drop_duplicates()),
        "distinct_EA_fractions": batch["EA_fraction"].nunique(),
        "distinct_loading_volumes": batch["V/ul"].nunique(),
        "same_molecule_batch_pairs": int(np.sum(counts * (counts - 1)) // 2),
        "chemical_batch_pair_distance_mean": float(pair_distances.mean()),
        "zero_chemical_distance_batch_pairs": int(np.sum(pair_distances < 1e-12)),
        **radius(distance, n, positions),
    }
    geometry["chemical_mean_radius_reduction_fraction"] = (
        1 - geometry["mean_radius_after"] / geometry["mean_radius_before"]
        if geometry["mean_radius_before"] else 0.0
    )
    geometry["strict_geometry"] = pure.geometry_pairs(frame, labeled, picked)
    if latent is not None:
        before = _squared_distances(latent[n:], latent[:n]).min(axis=1)
        after = np.minimum(before, _squared_distances(latent[n:], latent[n + positions]).min(axis=1))
        geometry["latent_mean_radius_reduction_fraction"] = (
            1 - float(after.mean() / before.mean()) if before.mean() else 0.0
        )
    return geometry


def analyze(args):
    source = seq.SOURCE_DATA
    if sha256_file(source) != CONFIG["source_sha256"]:
        raise RuntimeError("canonical metadata source digest changed")
    frame = pd.read_csv(source, usecols=sorted(pure.FEATURE_COLUMNS), dtype={"sample_id": str})
    ratios = frame["PE/EA"].str.split("/", expand=True).to_numpy(float)
    frame["EA_fraction"] = ratios[:, 1] / ratios.sum(axis=1)
    source_points = STAGE_A / "validation_points.csv"
    points = pd.read_csv(source_points).set_index(["method", "seed", "budget"], verify_integrity=True)
    manifest_raw = pure.git_data("purellm_export_manifest.json")
    manifest = json.loads(manifest_raw)
    published = json.loads(pure.git_data("paired_l333_anchor_receipts.json"))["paired_l333_by_seed"]
    curves = pure.numeric_export(manifest)
    rows, selections, pairs, sensitivity, bindings = [], [], [], [], []
    for seed in CONFIG["stage_a"]["seeds"]:
        split = seq._partition(seed)
        if not frame.sample_id.equals(split.sample_id.astype(str)):
            raise RuntimeError(f"canonical sample mapping differs for seed {seed}")
        split_path = seq.STUDY / f"splits/row_seed_{seed}.csv"
        l0 = split.loc[split.role.eq("l0"), "canonical_index"].to_numpy(int)
        u0 = split.loc[split.role.eq("u0"), "canonical_index"].to_numpy(int)
        anchor = verify_state(seed, 0, l0, u0, frame)
        latent, latent_digest = load_latent(args.capture, seed, anchor)
        distance = chemical.fixed_chemical_matrix(frame, l0, u0)
        n = len(l0)
        fixed = joint_coverage_select(distance, n, 32)
        fixed_ids = frame.iloc[u0[fixed]].sample_id.tolist()
        batches = {method: stage_a_batch(seed, method, anchor, points) for method in METHODS}
        pure_ids, pure_before, pure_after, pure_digest = pure.accepted_batch(
            seed, manifest, {"source_checkpoint_sha256": anchor["checkpoint_sha256"],
                             "source_checkpoint_state_hash": anchor["checkpoint_state_hash"]},
            published[str(seed)], sha256_file(split_path), curves,
        )
        batches["purellm"] = pure_ids, pure_digest, pure_before, pure_after
        batches["fixed_chemical_coverage32"] = fixed_ids, None, None, None
        lookup = {value: i for i, value in enumerate(frame.iloc[u0].sample_id)}
        for method, (ids, digest, before, after) in batches.items():
            if len(set(ids)) != 32 or len(ids) != 32 or not set(ids) <= lookup.keys():
                raise RuntimeError(f"batch L/U identity or uniqueness mismatch {seed} / {method}")
            positions = np.array([lookup[value] for value in ids])
            picked = u0[positions]
            geometry = batch_geometry(frame, l0, picked, positions, distance, latent)
            pairs.extend({"seed": seed, "method": method, **row} for row in geometry.pop("strict_geometry"))
            rows.append({
                "seed": seed, "method": method, "selection_source_sha256": digest,
                "ordered_selected_ids_hash": stable_hash(ids), "overlap_with_purellm": len(set(ids) & set(pure_ids)),
                "validation_nrmse_before": before, "validation_nrmse_after": after,
                "validation_run": "not fitted" if digest is None else (
                    "historical PureLLM" if method == "purellm" else "A100 Stage A"
                ), **geometry,
            })
            for order, (position, index, value) in enumerate(zip(positions, picked, ids), 1):
                selections.append({"seed": seed, "method": method, "selection_order": order,
                                   "pool_position": position, "canonical_index": index, "sample_id": value})
        bindings.append({"seed": seed, "split_sha256": sha256_file(split_path), "L333_receipt_sha256": stable_hash(anchor),
                         "L333_checkpoint_sha256": anchor["checkpoint_sha256"], "latent_capture_sha256": latent_digest,
                         "L333_ordered_ids_hash": anchor["input"]["ordered_L_t_hash"],
                         "U0_ordered_ids_hash": anchor["input"]["ordered_U_t_hash"]})
        permuted_ids = deterministic_random_permutation(frame.iloc[u0].sample_id.tolist(), seed)
        permutation = u0[np.array([lookup[value] for value in permuted_ids])]
        for source_round in SCALE_ROUNDS:
            admitted = permutation[:32 * source_round]
            labeled, pool = np.r_[l0, admitted], u0[~np.isin(u0, admitted)]
            state = verify_state(seed, source_round, labeled, pool, frame)
            n = len(labeled)
            if not source_round:
                dynamic = fixed_scale = distance
            else:
                dynamic = chemical.fixed_chemical_matrix(frame, labeled, pool)
                fixed_scale = chemical.fixed_chemical_matrix(frame, labeled, pool, scale_count=len(l0))
            dyn_pick = joint_coverage_select(dynamic, n, 32)
            l0_pick = joint_coverage_select(fixed_scale, n, 32)
            sensitivity.append({
                "seed": seed, "labels": n, "canonical_order_state_hash": stable_hash(state),
                "overlap_B32": len(set(dyn_pick) & set(l0_pick)), "ordered_B32_identical": np.array_equal(dyn_pick, l0_pick),
                "dynamic_B32_ids_hash": stable_hash(frame.iloc[pool[dyn_pick]].sample_id.tolist()),
                "L333_scale_B32_ids_hash": stable_hash(frame.iloc[pool[l0_pick]].sample_id.tolist()),
                "dynamic_diagonal_max_abs": float(np.abs(dynamic.diagonal()).max()),
                "L333_scale_diagonal_max_abs": float(np.abs(fixed_scale.diagonal()).max()),
                "dynamic_max_radius_after_dynamic_batch": radius(dynamic, n, dyn_pick)["max_radius_after"],
                "dynamic_max_radius_after_L333_scale_batch": radius(dynamic, n, l0_pick)["max_radius_after"],
                "L333_scale_max_radius_after_dynamic_batch": radius(fixed_scale, n, dyn_pick)["max_radius_after"],
                "L333_scale_max_radius_after_L333_scale_batch": radius(fixed_scale, n, l0_pick)["max_radius_after"],
            })
        print(f"Verified first batches and four scaling states for seed {seed}", flush=True)
    return rows, selections, pairs, sensitivity, bindings, source_points, manifest_raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, help="Optional V2 capture_frozen root providing hash-verified L333 latent.")
    parser.add_argument("--output", type=Path, default=STUDY / "chemical_diagnostics")
    args = parser.parse_args()
    rows, selections, pairs, sensitivity, bindings, source_points, manifest_raw = analyze(args)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in {
        "L333_batches.csv": rows, "L333_ordered_choices.csv": selections,
        "L333_strict_pairs.csv": pairs, "scale_sensitivity.csv": sensitivity,
    }.items():
        pd.DataFrame(data).to_csv(args.output / name, index=False)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    samples = pd.DataFrame(rows)
    grouped = samples.groupby("method", sort=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), layout="constrained")
    names = ["Random", "Hybrid", "CW-LCMD", "Gradient-IVR", "Core-set", "PureLLM", "Fixed Chemical"]
    for axis, column, title in zip(axes, ("new_molecules", "chemical_mean_radius_reduction_fraction"),
                                   ("Previously unobserved molecules", "Mean chemical radius reduction")):
        axis.barh(names, grouped[column].mean(), xerr=grouped[column].std(), color="#326e85", alpha=0.85)
        axis.set_title(title)
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.2)
    fig.savefig(args.output / "L333_geometry.png", dpi=180)
    plt.close(fig)
    source_paths = (Path(__file__), Path(chemical.__file__), V2 / "numerical_selectors.py", source_points)
    receipt = {
        "source_sha256": CONFIG["source_sha256"], "source_code_and_records_sha256": {
            str(path.relative_to(ROOT)): sha256_file(path) for path in source_paths},
        "purellm_export_commit": CONFIG["purellm_export_commit"], "purellm_export_manifest_sha256": pure.sha(manifest_raw),
        "verified_L333_bindings": bindings, "frozen_scale_states": len(sensitivity),
        "available_latent_states": sum(row["latent_capture_sha256"] is not None for row in bindings),
        "methods_per_L333_state": len(METHODS) + 2, "new_model_fits": 0, "new_label_reveals": 0,
        "test_truth_reads": 0, "new_paid_api_calls": 0,
        "environment": {"python": platform.python_version(), **{name: version(name) for name in (
            "numpy", "pandas", "rdkit", "matplotlib")}},
        "output_sha256": {path.name: sha256_file(path) for path in sorted(args.output.iterdir())
                          if path.suffix in {".csv", ".png"}},
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
