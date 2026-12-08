"""Compare post-fit q50 kernels on identical fixed pre-query supports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .pilot import ARMS, read
from src.qgeognn_al.active_learning_v2 import runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.gradient_features import state_dict_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.models import load_predictor_checkpoint
from src.qgeognn_al.resources import SOURCE_DATA, SOURCE_GRAPH_CACHE
from studies.active_learning.numerical_al_v2_20261127.analyze_gradients import ivr
from studies.active_learning.numerical_al_v2_20261127.gradients import extract_bank
from studies.active_learning.numerical_al_v2_20261127.states import CONFIG, load_model


def jacobian(checkpoint, expected_sha, state_hash, indices, features, graphs, expected_prep):
    if sha256_file(checkpoint) != expected_sha:
        raise ValueError(f"Unbound checkpoint: {checkpoint}")
    model = load_model(checkpoint, state_hash)
    prep = torch.load(checkpoint, map_location="cpu", weights_only=False)["preprocessing"]
    if (prep["scaler"] != expected_prep["scaler"]
            or prep["target_scales"] != expected_prep["target_scales"]):
        raise ValueError(f"Changed fixed preprocessing: {checkpoint}")
    scales = [prep["target_scales"][endpoint] for endpoint in ("V1", "V2")]
    atom, angle = runner.make_label_scrubbed_graphs(features.iloc[indices], graphs, prep["scaler"])
    local = np.arange(len(indices))
    key = (512, 157 + 4_000_037)
    gradient = extract_bank(model, zip(*runner.loader_pair(atom, angle, local, 4), strict=True), local,
                            maps=[key], engine="chunk", block_size=4)[key]
    return gradient.astype(float) / np.asarray(scales)[None, :, None]


def gram_facts(bank, n_labeled):
    features = bank.reshape(2 * len(bank), -1)
    centered = features - features.mean(axis=0)
    gram = centered @ centered.T
    vectors = np.linalg.eigh(gram)[1][:, -10:]
    scores = ivr(bank, n_labeled)["initial_scores"]
    top = set(np.argsort(-scores, kind="stable")[:10])
    return gram, vectors, top


def comparison(reference, results):
    kg, eig, top = reference
    qg, qig, qtop = results
    return {
        "centered_kernel_alignment": float(np.sum(kg * qg) / (np.linalg.norm(kg) * np.linalg.norm(qg))),
        "top10_eigenspace_overlap_fraction": float(np.linalg.norm(eig.T @ qig) ** 2 / 10),
        "top10_singleton_acquisition_overlap_rows": len(top & qtop),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "subset", "early-base", "late-base", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if (sha256_file(SOURCE_DATA) != CONFIG["source_sha256"]
            or sha256_file(SOURCE_GRAPH_CACHE) != CONFIG["graph_cache_sha256"]):
        raise ValueError("Canonical dataset or graph cache changed")
    features = seq.load_features(SOURCE_DATA)
    graphs = torch.load(SOURCE_GRAPH_CACHE, map_location="cpu", weights_only=False)
    torch.set_num_threads(2)
    rows = []
    with threadpool_limits(2):
        for state in read(args.subset)["states"]:
            budget = state["budget"]
            checkpoint = args.early_base if budget == 333 else args.late_base
            if sha256_file(checkpoint) != state["checkpoint_sha256"]:
                raise ValueError("Reference checkpoint differs from exact audit")
            prep = torch.load(checkpoint, map_location="cpu", weights_only=False)["preprocessing"]
            state_hash = state_dict_hash(load_predictor_checkpoint(checkpoint))
            indices = state["canonical_indices"]
            n_labeled = CONFIG["diagnostics"]["exact_gradient_sample"]["labeled"]
            reference = gram_facts(
                jacobian(checkpoint, state["checkpoint_sha256"], state_hash, indices, features, graphs, prep),
                n_labeled,
            )
            for arm in ("same_L", *ARMS[budget]):
                path = args.pilot / f"L{budget}" / arm
                if not (path / "fit_audit.json").is_file() or not (path / "best.pt").is_file():
                    continue
                fit = read(path / "fit_audit.json")
                if fit["initialization_hash"] != state_hash or fit["test_labels_used_for_fit_or_checkpoint_selection"]:
                    raise ValueError(f"Invalid warm-start audit: {path}")
                post = gram_facts(
                    jacobian(path / "best.pt", fit["checkpoint_sha256"], fit["checkpoint_state_hash"],
                             indices, features, graphs, prep),
                    n_labeled,
                )
                rows.append({
                    "budget": budget, "arm": arm, "indices": indices,
                    "base_checkpoint_sha256": state["checkpoint_sha256"],
                    "fit_checkpoint_sha256": fit["checkpoint_sha256"], **comparison(reference, post),
                })
    if not rows:
        raise RuntimeError("No sealed warm-start or same-L model was found")
    with args.output.open("x") as handle:
        json.dump({"label_reads": 0, "states": rows}, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
