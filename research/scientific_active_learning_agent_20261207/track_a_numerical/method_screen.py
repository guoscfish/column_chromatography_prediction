"""Run an X-only candidate screen for two numerical acquisition variants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from .training_aware import select_training_aware, training_loss_derivative
from src.qgeognn_al.active_learning_v2 import runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA, SOURCE_GRAPH_CACHE
from src.qgeognn_al.training.predictor import target_loss
from studies.active_learning.numerical_al_v2_20261127.analyze_gradients import factorize, overlap
from studies.active_learning.numerical_al_v2_20261127.gradients import extract_bank
from studies.active_learning.numerical_al_v2_20261127.posterior import gradient_ivr
from studies.active_learning.numerical_al_v2_20261127.states import CONFIG, load_model


def verify_derivative():
    truth = torch.tensor([[1.0, 8.0], [5.0, 1.0], [3.0, 7.0]], dtype=torch.float64)
    prediction = torch.tensor([[2.0, 1.0, 4.0, 6.0, 9.0, 8.0], [5.0, 4.0, 5.0, 0.0, 1.0, 3.0],
                               [3.0, 3.0, 3.0, 8.0, 7.0, 7.0]], dtype=torch.float64, requires_grad=True)
    actual = sum(target_loss(truth[:, j], prediction[:, j*3:(j+1)*3]) for j in range(2))
    grad = torch.autograd.grad(actual, prediction)[0].detach().numpy() * len(truth)
    candidate = training_loss_derivative(truth.numpy(), prediction.detach().numpy())
    np.testing.assert_allclose(grad, candidate, rtol=1e-12, atol=1e-12)
    return float(np.max(np.abs(grad - candidate)))


def run_state(state, directory, checkpoint, frame, graphs, full_pool):
    tick = time.perf_counter()
    seed = state["seed"]
    partition = seq._partition(seed)
    if not np.array_equal(frame.sample_id.to_numpy(), partition.sample_id.to_numpy()):
        raise RuntimeError("Candidate feature order differs from row split")
    fit = json.loads((directory / "fit_receipt.json").read_text())
    if sha256_file(checkpoint) != state["checkpoint_sha256"] or fit["fit"]["checkpoint_sha256"] != state["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint bytes do not bind to the audited state")
    support = {}
    for kind in ("labeled", "unlabeled"):
        name = f"{kind}_indices.npy"
        if sha256_file(directory / name) != fit["files"][name]:
            raise RuntimeError(f"Unbound availability: {kind}")
        support[kind] = np.load(directory / name, allow_pickle=False)
    if (fit["test_truth_access_count"] or len(support["labeled"]) != state["budget"]
            or stable_hash(partition.sample_id.iloc[support["labeled"]].tolist()) != fit["labeled_ids_hash"]):
        raise RuntimeError("Observed support does not bind to the historical run")
    if full_pool:
        n_labeled = len(support["labeled"])
        subset = np.r_[support["labeled"], support["unlabeled"]]
    else:
        n_labeled = CONFIG["diagnostics"]["exact_gradient_sample"]["labeled"]
        subset = np.array(state["canonical_indices"])
    if (not set(subset[:n_labeled]) <= set(support["labeled"])
            or not set(subset[n_labeled:]) <= set(support["unlabeled"])):
        raise RuntimeError("Numerical screen crosses an L/U boundary")
    ids = partition.sample_id.iloc[subset[:n_labeled]].tolist()
    store = RestrictedLabelStore(SOURCE_DATA, partition)
    known = [row for row in ids if store.roles[row] == "u0"]
    if known:
        store.freeze_acquisitions(known)
    observed = {}
    for role in ("l0", "u0"):
        requested = [row for row in ids if store.roles[row] == role]
        if requested:
            purpose = "initial_fit" if role == "l0" else "after_acquisition_fit"
            observed.update(zip(requested, store.reveal(requested, purpose), strict=True))
    observations = np.array([observed[row] for row in ids])
    model = load_model(checkpoint, fit["fit"]["checkpoint_state_hash"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    preprocess = payload["preprocessing"]
    scales = np.array([preprocess["target_scales"][target] for target in ("V1", "V2")])
    atoms, angles = runner.make_label_scrubbed_graphs(frame.iloc[subset], graphs, preprocess["scaler"])
    local = np.arange(len(subset))
    predicted, order = runner.predict_outputs(model, atoms, angles, local)
    if not np.array_equal(order, local):
        raise RuntimeError("Candidate prediction order differs")
    mapping = (512, seed + 4_000_037)
    jac = extract_bank(model, zip(*runner.loader_pair(atoms, angles, local, 4), strict=True), local,
                       maps=[mapping], outputs=tuple(range(6)), engine="chunk",
                       training_outputs=True)[mapping]
    median_bank = jac[:, (1, 4)].astype(float) / scales[None, :, None]
    if not full_pool:
        median_bank, _ = factorize(median_bank)
    median_l, median_u = median_bank[:n_labeled], median_bank[n_labeled:]

    def calibrated(precision, replay=None):
        return gradient_ivr(median_u, median_l, median_u, 32, prior_precision=precision,
                            observation_noise=np.eye(2), risk_weights=(0.5, 0.5),
                            selected_candidate_positions=replay)

    base = calibrated(1.0)
    aware = select_training_aware(jac[:n_labeled], jac[n_labeled:], predicted[:n_labeled],
                                  predicted[n_labeled:], observations, scales)
    methods = {
        "ta_current_u_ivr": base,
        "ta_ivr_relative_precision_025": calibrated(0.25),
        "ta_ivr_relative_precision_4": calibrated(4.0),
        "ta_loss_contrast_ivr_r0": aware,
    }
    previous = base["audit"]["initial_risk"]
    rows = []
    for method, result in methods.items():
        batch = result["selected_candidate_positions"]
        risk = calibrated(1.0, batch)["audit"]["final_risk"]
        rows.append({
            "method": method, "positions": subset[n_labeled + np.asarray(batch)].tolist(),
            "baseline_b32_overlap": float(overlap(base["selected_candidate_positions"], batch)),
            "initial_scores_spearman_vs_baseline": float(spearmanr(base["initial_scores"], result["initial_scores"]).statistic),
            "own_objective_relative_risk_reduction": 1 - result["audit"]["final_risk"] / result["audit"]["initial_risk"],
            "batch_relative_risk_reduction_under_baseline_objective": 1 - risk / previous,
        })
    return {
        "seed": seed, "budget": state["budget"], "checkpoint_sha256": state["checkpoint_sha256"],
        "methods": rows, "known_L_labels_read": len(ids), "current_U_labels_read": 0,
        "pool_rows": len(subset) - n_labeled, "ordered_pool_sha256": stable_hash(subset[n_labeled:].tolist()),
        "test_labels_read": 0, "training_fits": 0, "wall_seconds": time.perf_counter() - tick,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("subset", "early-source", "late-source", "late-checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--full-pool", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    for path, key in ((SOURCE_DATA, "source_sha256"), (SOURCE_GRAPH_CACHE, "graph_cache_sha256")):
        if sha256_file(path) != CONFIG[key]:
            raise RuntimeError(f"Canonical resource differs: {key}")
    subsets = json.loads(args.subset.read_text())
    sources = [(args.early_source, args.early_source / "model/best.pt"),
               (args.late_source, args.late_checkpoint)]
    derivative_error = verify_derivative()
    frame = seq.load_features(SOURCE_DATA)
    graphs = torch.load(SOURCE_GRAPH_CACHE, map_location="cpu", weights_only=False)
    torch.set_num_threads(2)
    with threadpool_limits(2):
        states = [run_state(state, source, model, frame, graphs, args.full_pool)
                  for state, (source, model) in zip(subsets["states"], sources, strict=True)]
    args.output.write_text(json.dumps({
        "qualification": "x_only_full_pool_screen" if args.full_pool else "subset_mechanism_only",
        "maximum_loss_derivative_autograd_error": derivative_error,
        "states": states, "test_truth_access_count": 0,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
