"""Measure real fixed-checkpoint sketch error and exact risk on registered subsets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.qgeognn_al.active_learning_v2.gradient_features import countsketch_mapping
from src.qgeognn_al.active_learning_v2.gradient_transforms import (
    center_width_transform, output_whitening_transform, raw_output_transform,
)
from src.qgeognn_al.active_learning_v2.lcmd import _squared_distances
from src.qgeognn_al.artifacts import sha256_file

from .gradients import project_bank
from .numerical_selectors import lcmd_tp_v2
from .posterior import gradient_ivr
from .states import CONFIG


def factorize(jacobian):
    flat = jacobian.reshape(2 * len(jacobian), -1)
    gram = flat @ flat.T
    values, vectors = np.linalg.eigh(gram)
    if values[0] < -1e-10 * values[-1]:
        raise RuntimeError("exact gradient Gram is not numerically PSD")
    return (vectors * np.sqrt(np.maximum(values, 0))).reshape(len(jacobian), 2, -1), gram


def relative_error(actual, reference):
    denominator = np.linalg.norm(reference)
    return np.linalg.norm(actual - reference) / denominator if denominator else 0.0


def effective_rank(gram):
    spectrum = np.maximum(np.linalg.eigvalsh(gram), 0.0)
    positive = spectrum[spectrum > 0]
    p = positive / positive.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def sketch(jacobian, dimension, seed):
    n, outputs, params = jacobian.shape
    buckets, signs = (x.numpy()[:params] for x in countsketch_mapping(params, dimension, seed))
    projected = np.stack([np.bincount(buckets, weights=flat * signs, minlength=dimension)
                          for flat in jacobian.reshape(-1, params)])
    return projected.reshape(n, outputs, dimension)


def ivr(jacobian, n_labeled, positions=None):
    config = CONFIG["acquisition"]
    return gradient_ivr(jacobian[n_labeled:], jacobian[:n_labeled], jacobian[n_labeled:], 32,
                        prior_precision=config["gradient"]["prior_precision"],
                        observation_noise=config["observation_noise_standardized"],
                        risk_weights=config["endpoint_weights_on_standardized_q50"],
                        selected_candidate_positions=positions)


def overlap(a, b):
    return len(set(a) & set(b)) / len(a)


def analyze(path):
    receipt = json.loads((path / "receipt.json").read_text())
    if sha256_file(path / "arrays.npz") != receipt["arrays_sha256"]:
        raise RuntimeError("exact gradient capture digest changed")
    scales = [receipt["endpoint_scales"][target] for target in ("V1", "V2")]
    seed = receipt["seed"]
    n_labeled = CONFIG["diagnostics"]["exact_gradient_sample"]["labeled"]
    timings = dict(cpu_extraction_seconds=receipt["gradient_seconds"], seed=seed)
    with np.load(path / "arrays.npz") as archive:
        raw = archive["exact_gradient"].astype(np.float64)
        head = archive["head_gradient"].astype(np.float64)
        l0 = archive["l0_truth"]
        order = archive["gradient_subset_order"]
    transformations = {
        "standardized_endpoints": raw_output_transform(scales)[0],
        "center_width": center_width_transform(l0)[0],
        "l0_whitening": output_whitening_transform(l0, scales)[0],
    }
    oracle_bank = project_bank(raw, transformations["standardized_endpoints"], concatenate=False)
    exact, joint_gram = factorize(oracle_bank)
    exact_result = ivr(exact, n_labeled)
    oracle_risk = exact_result["audit"]
    exact_batch = exact_result["selected_candidate_positions"]
    reference = {}
    batches = []
    for name, transform in transformations.items():
        features = project_bank(raw, transform)
        gram = features @ features.T
        distances = _squared_distances(features, features)
        selection = lcmd_tp_v2(features[n_labeled:], features[:n_labeled], 32)
        reference[name] = gram, distances, selection
        batches.extend({"seed": seed, "geometry": name, "representation": "exact", "dimension": raw.shape[-1],
                        "mapping_offset": -1, "order": i, "canonical_index": int(order[n_labeled + p])}
                       for i, p in enumerate(selection.selected_pool_positions))

    rows = []
    variants = [("exact_head", head.shape[-1], -1, head, 0.0)]
    for kind, dimension, offset, projected, seconds in variants + [
        ("full_sketch", dimension, offset, None, None)
        for dimension in CONFIG["diagnostics"]["projection_dimensions"]
        for offset in CONFIG["diagnostics"]["projection_seed_offsets"]
    ]:
        if projected is None:
            started = time.perf_counter()
            projected = sketch(raw, dimension, seed + offset)
            seconds = time.perf_counter() - started
        standardized = project_bank(projected, transformations["standardized_endpoints"], concatenate=False)
        approx, approx_gram = factorize(standardized)
        started = time.perf_counter()
        result = ivr(approx, n_labeled)
        approx_positions = result["selected_candidate_positions"]
        replay = ivr(exact, n_labeled, approx_positions)["audit"]
        denominator = oracle_risk["initial_risk"] - oracle_risk["final_risk"]
        regret = (replay["final_risk"] - oracle_risk["final_risk"]) / denominator if denominator else 0
        common = {
            **timings, "representation": kind, "dimension": dimension, "mapping_offset": offset,
            "projection_seconds": seconds, "subset_ivr_seconds": time.perf_counter() - started,
            "joint_gram_relative_error": relative_error(approx_gram, joint_gram),
            "exact_joint_effective_rank": effective_rank(joint_gram),
            "joint_effective_rank": effective_rank(approx_gram),
            "ivr_singleton_spearman": spearmanr(exact_result["initial_scores"], result["initial_scores"]).statistic,
            "ivr_b32_overlap": overlap(exact_batch, approx_positions),
            "exact_target_risk_initial": oracle_risk["initial_risk"],
            "exact_target_risk_after_exact_greedy": oracle_risk["final_risk"],
            "exact_target_risk_after_approximate_batch": replay["final_risk"],
            "greedy_exact_objective_relative_regret": regret,
        }
        for name, transform in transformations.items():
            features = project_bank(projected, transform)
            gram = features @ features.T
            distances = _squared_distances(features, features)
            full_gram, full_distance, full_sel = reference[name]
            selection = lcmd_tp_v2(features[n_labeled:], features[:n_labeled], 32)
            positions = selection.selected_pool_positions
            rows.append({
                **common, "geometry": name, "geometry_gram_relative_error": relative_error(gram, full_gram),
                "geometry_distance_relative_error": relative_error(distances, full_distance),
                "geometry_effective_rank": effective_rank(gram),
                "lcmd_first_distance_spearman": spearmanr(full_sel.initial_nearest_sq_distance,
                                                          selection.initial_nearest_sq_distance).statistic,
                "lcmd_b32_overlap": overlap(positions, full_sel.selected_pool_positions),
            })
            batches.extend({"seed": seed, "geometry": name, "representation": kind, "dimension": dimension,
                            "mapping_offset": offset, "order": i, "canonical_index": int(order[n_labeled + p])}
                           for i, p in enumerate(positions))
    return rows, batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows, all_batches = [], []
    for seed in CONFIG["stage_a"]["seeds"]:
        rows, batches = analyze(args.capture / f"seed_{seed}_round_00")
        all_rows.extend(rows)
        all_batches.extend(batches)
        print(f"Compared exact and sketched gradients for seed {seed}", flush=True)
    results = pd.DataFrame(all_rows)
    results.to_csv(args.output / "gradient_approximation.csv", index=False)
    pd.DataFrame(all_batches).to_csv(args.output / "gradient_lcmd_batches.csv", index=False)
    comparison = results.query("representation == 'full_sketch' and geometry == 'standardized_endpoints'")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), layout="constrained")
    for axis, column, label in zip(
        axes, ("joint_gram_relative_error", "greedy_exact_objective_relative_regret"),
        ("Joint Gram relative error", "Relative exact risk regret"), strict=True,
    ):
        for dimension, sub in comparison.groupby("dimension"):
            jitter = np.linspace(-25, 25, len(sub))
            axis.scatter(dimension + jitter, sub[column], alpha=0.7, s=19)
        axis.set(xlabel="CountSketch dimension", ylabel=label, xticks=[512, 1024, 2048])
        axis.grid(alpha=0.2)
    fig.savefig(args.output / "gradient_approximation.png", dpi=180)


if __name__ == "__main__":
    main()
