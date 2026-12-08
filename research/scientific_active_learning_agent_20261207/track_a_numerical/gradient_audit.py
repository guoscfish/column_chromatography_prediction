"""Compare q50 sketch representations and verify derivatives on two fixed states."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.runner import make_label_scrubbed_graphs, predict_outputs
from src.qgeognn_al.active_learning_v2.sequential_runner import _partition
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA, SOURCE_GRAPH_CACHE
from src.qgeognn_al.training.predictor import loader_pair
from studies.active_learning.numerical_al_v2_20261127.analyze_gradients import factorize, ivr, overlap, relative_error, sketch
from studies.active_learning.numerical_al_v2_20261127.gradients import extract_bank
from studies.active_learning.numerical_al_v2_20261127.states import CONFIG, load_model


def finite_difference(model, atoms, angles, exact, scales):
    count = 4
    indices = np.arange(count)
    direction = exact[0, 0].astype(np.float64)
    norm = np.linalg.norm(direction)
    if norm == 0:
        raise RuntimeError("Preregistered finite-difference reference gradient is zero")
    direction /= norm
    slope = np.einsum("ijk,k->ij", exact[:count], direction) / scales
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    initial = [parameter.detach().clone() for parameter in params]
    sizes = np.cumsum([parameter.numel() for parameter in params])[:-1]
    delta = [torch.from_numpy(chunk).reshape(parameter.shape).to(parameter) for chunk, parameter
             in zip(np.split(direction, sizes), params, strict=True)]
    rows = []
    for step in (3e-4, 1e-4, 3e-5):
        output = []
        for sign in (-1, 1):
            with torch.no_grad():
                for parameter, state, vector in zip(params, initial, delta, strict=True):
                    parameter.copy_(state + sign * step * vector)
            output.append(predict_outputs(model, atoms, angles, indices)[0][:, (1, 4)])
        observed = (output[1] - output[0]) / (2 * step * scales)
        rows.append({
            "step": step, "rows": count,
            "relative_slope_error": float(relative_error(observed, slope)),
            "reference_z_slopes": slope.tolist(), "finite_difference_z_slopes": observed.tolist(),
            "sign_agreement_informative_entries": float(np.mean(np.sign(slope[np.abs(slope) > 1e-4])
                                                               == np.sign(observed[np.abs(slope) > 1e-4]))),
        })
    with torch.no_grad():
        for parameter, state in zip(params, initial, strict=True):
            parameter.copy_(state)
    return rows


def analyze_state(seed, budget, source, checkpoint, frame, graphs):
    started = time.perf_counter()
    receipt = json.loads((source / "fit_receipt.json").read_text())
    fit = receipt["fit"]
    if sha256_file(checkpoint) != fit["checkpoint_sha256"] or receipt["test_truth_access_count"]:
        raise RuntimeError(f"Checkpoint does not match the archived source: {source}")
    arrays = []
    for name in ("labeled_indices.npy", "unlabeled_indices.npy"):
        path = source / name
        if sha256_file(path) != receipt["files"][name]:
            raise RuntimeError(f"Unbound subset input: {path}")
        arrays.append(np.load(path, allow_pickle=False))
    labeled, pool = arrays
    split = _partition(seed)
    outer = split.loc[split.role.isin(["l0", "u0"]), "canonical_index"].to_numpy(int)
    if len(labeled) != budget or not np.array_equal(np.sort(np.r_[labeled, pool]), np.sort(outer)):
        raise RuntimeError("Audit support is not the canonical outer-train partition")
    sample = CONFIG["diagnostics"]["exact_gradient_sample"]
    rng = np.random.default_rng(seed + sample["row_seed_offset"])
    n_labeled = sample["labeled"]
    indices = np.r_[rng.choice(labeled, n_labeled, replace=False),
                    rng.choice(pool, sample["unlabeled"], replace=False)]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = load_model(checkpoint, fit["checkpoint_state_hash"])
    preprocessing = payload["preprocessing"]
    scales = np.array([preprocessing["target_scales"][key] for key in ("V1", "V2")])
    atoms, angles = make_label_scrubbed_graphs(frame.iloc[indices], graphs, preprocessing["scaler"])
    local = np.arange(len(indices))
    exact = extract_bank(model, zip(*loader_pair(atoms, angles, local, 4), strict=True), local,
                         engine="chunk", block_size=4)[None]
    checks = finite_difference(model, atoms, angles, exact, scales)
    standardized = exact.astype(np.float64) / scales[None, :, None]
    factor, gram = factorize(standardized)
    exact_result = ivr(factor, n_labeled)
    exact_audit = exact_result["audit"]
    exact_positions = exact_result["selected_candidate_positions"]
    rows = []
    for dim in CONFIG["diagnostics"]["projection_dimensions"]:
        for offset in CONFIG["diagnostics"]["projection_seed_offsets"]:
            projected = sketch(standardized, dim, seed + offset)
            approx, approx_gram = factorize(projected)
            score = ivr(approx, n_labeled)
            positions = score["selected_candidate_positions"]
            replay = ivr(factor, n_labeled, positions)["audit"]
            gain_exact = exact_audit["initial_risk"] - exact_audit["final_risk"]
            rows.append({
                "dimension": dim, "sketch_seed": seed + offset,
                "gram_relative_frobenius": float(relative_error(approx_gram, gram)),
                "ivr_singleton_spearman": float(spearmanr(exact_result["initial_scores"], score["initial_scores"]).statistic),
                "ivr_b32_overlap": float(overlap(exact_positions, positions)),
                "target_risk_exact_b32": exact_audit["final_risk"],
                "target_risk_sketch_b32_under_exact_kernel": replay["final_risk"],
                "exact_risk_reduction_relative_regret": (replay["final_risk"] - exact_audit["final_risk"]) / gain_exact,
                "selected_canonical_indices": indices[n_labeled + np.asarray(positions)].tolist(),
            })
    return {
        "budget": budget, "seed": seed, "checkpoint_sha256": fit["checkpoint_sha256"],
        "canonical_indices": indices.tolist(), "exact_selected_canonical_indices": indices[n_labeled + np.asarray(exact_positions)].tolist(),
        "finite_difference": checks, "sketches": rows, "wall_seconds": time.perf_counter() - started,
    }


def main():
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("early-source", "late-source", "late-checkpoint", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha256_file(SOURCE_DATA) != CONFIG["source_sha256"] or sha256_file(SOURCE_GRAPH_CACHE) != CONFIG["graph_cache_sha256"]:
        raise RuntimeError("Canonical source or graph cache differs")
    features = ("sample_id", "canonical_smiles", "PE/EA", "loading solvent", "Density g/ml",
                "V/ul", "Volume of loading solvent/ul")
    frame = pd.read_csv(SOURCE_DATA, usecols=list(features))
    graphs = torch.load(SOURCE_GRAPH_CACHE, map_location="cpu", weights_only=False)
    torch.set_num_threads(2)
    states = []
    with threadpool_limits(2):
        for budget, source, checkpoint in (
            (333, args.early_source, args.early_source / "model/best.pt"),
            (525, args.late_source, args.late_checkpoint),
        ):
            states.append(analyze_state(157, budget, source, checkpoint, frame, graphs))
            print(f"Audited L{budget}", flush=True)
    args.output.write_text(json.dumps({"states": states, "label_reads": 0, "gpu_fits": 0}, indent=2) + "\n")


if __name__ == "__main__":
    main()
