"""Measure the forward effect of including an observed B32 in BatchNorm statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA, SOURCE_GRAPH_CACHE
from src.qgeognn_al.training.predictor import loader_pair
from studies.active_learning.numerical_al_v2_20261127.states import CONFIG, load_model


def compare(budget, arm, source, checkpoint, observed, features, graphs):
    record = json.loads((source / "fit_receipt.json").read_text())
    paths = [source / f"{kind}_indices.npy" for kind in ("labeled", "unlabeled")]
    if (sha256_file(checkpoint) != record["fit"]["checkpoint_sha256"] or record["test_truth_access_count"]
            or any(sha256_file(path) != record["files"][path.name] for path in paths)):
        raise ValueError("Unbound frozen source")
    labeled, pool = [np.load(path, allow_pickle=False) for path in paths]
    ids = dict(zip(features.sample_id, range(len(features)), strict=True))
    picked = [ids[row] for row in observed]
    if len(labeled) != budget or len(picked) != 32 or len(set(picked)) != 32 or not set(picked) <= set(pool):
        raise ValueError("Invalid B32 from the historical transition")
    model = load_model(checkpoint, record["fit"]["checkpoint_state_hash"])
    prep = torch.load(checkpoint, map_location="cpu", weights_only=False)["preprocessing"]
    scales = [prep["target_scales"][name] for name in ("V1", "V2")]
    atoms, angles = runner.make_label_scrubbed_graphs(features.iloc[np.r_[labeled, picked]], graphs, prep["scaler"])

    def predict(count, training):
        model.train(training)
        first, second = next(zip(*loader_pair(atoms, angles, np.arange(count)), strict=True))
        with torch.no_grad():
            return model(first, second).numpy()[:budget, (1, 4)]

    def rmse(first, second):
        return np.sqrt(np.mean(((first - second) / scales) ** 2, axis=0)).tolist()

    evaluation = predict(budget, False)
    evaluation_b32 = predict(budget + 32, False)
    training = predict(budget, True)
    training_b32 = predict(budget + 32, True)
    return {
        "budget": budget, "arm": arm, "checkpoint_sha256": record["fit"]["checkpoint_sha256"],
        "batch_order_sha256": stable_hash(observed), "l_rows": budget,
        "train_vs_eval_endpoint_rms_z": rmse(training, evaluation),
        "old_rows_eval_context_effect_rms_z": rmse(evaluation_b32, evaluation),
        "old_rows_train_context_effect_rms_z": rmse(training_b32, training),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("early-source", "late-source", "late-checkpoint", "archived-batches", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    if sha256_file(SOURCE_DATA) != CONFIG["source_sha256"] or sha256_file(SOURCE_GRAPH_CACHE) != CONFIG["graph_cache_sha256"]:
        raise ValueError("Canonical data or graph cache changed")
    torch.set_num_threads(2)
    batches = pd.read_csv(args.archived_batches, usecols=["sample_id", "budget", "arm", "seed"])
    features = seq.load_features(SOURCE_DATA)
    graphs = torch.load(SOURCE_GRAPH_CACHE, map_location="cpu", weights_only=False)
    states = []
    for budget, arm, source, checkpoint in (
        (333, "current_ivr", args.early_source, args.early_source / "model/best.pt"),
        (525, "handoff_ivr", args.late_source, args.late_checkpoint),
    ):
        rows = batches.loc[batches.seed.eq(157) & batches.budget.eq(budget) & batches.arm.eq(arm), "sample_id"]
        states.append(compare(budget, arm, source, checkpoint, rows.tolist(), features, graphs))
    with args.output.open("x") as handle:
        json.dump({
            "qualification": "one frozen checkpoint per state and one observed B32; label-scrubbed X-only graph batches; temporary model disposable",
            "label_reads": 0, "gpu_fits": 0, "states": states,
            "cpu_wall_seconds": time.perf_counter() - started,
        }, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
