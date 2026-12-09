"""Extract label-free CPU trajectory banks for the frozen seed-157 L333 case."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.benchmark_protocol import load_features, package_versions
from src.qgeognn_al.active_learning_v2.gradient_features import state_dict_hash
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.active_learning_v2.runner import make_label_scrubbed_graphs
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.models.qgeognn_v2 import load_predictor_checkpoint
from src.qgeognn_al.resources import SOURCE_DATA, SOURCE_GRAPH_CACHE
from studies.active_learning.numerical_al_v3_long_horizon_20261129.admission import formal_partition

from .fast_trajectory_banks import CONFIG as V5_CONFIG, _cpu_raw
from .layerwise_audit import N0_TABLE, SOURCE_CONFIG, frozen_source

SEED = 157
BUDGET = 333
STAGES = ("epoch_10", "epoch_30", "epoch_80", "best")
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SELECTION = ROOT / (
    "studies/active_learning/numerical_al_v4_method_improvement_20261202/receipts/completed_v4/"
    "phase_A/rounds/common-current_ivr-157/round_00/selection_receipt.json"
)


def extract(args):
    started = time.perf_counter()
    if sha256_file(SOURCE_DATA) != SOURCE_CONFIG["source_sha256"] or (
        sha256_file(SOURCE_GRAPH_CACHE) != SOURCE_CONFIG["graph_cache_sha256"]
    ):
        raise ValueError("Canonical source feature or graph hash differs")
    features = load_features(SOURCE_DATA)
    ids = features.sample_id.astype(str).to_numpy()
    curves = pd.read_csv(N0_TABLE, usecols=["method", "seed", "budget", "checkpoint_sha256", "provenance"])
    anchor, = curves.loc[curves.method.eq("N0") & curves.seed.eq(SEED)
                         & curves.budget.eq(BUDGET) & curves.provenance.eq("current"), "checkpoint_sha256"]
    l, u, _, _, _, prep = frozen_source(args.historical, BUDGET, ids, {BUDGET: anchor})
    ordered = np.r_[l, u]
    old_pick = json.loads(args.historical_selection.read_text())
    old_contract = old_pick["acquisition_contract"]
    historic_ids = old_pick["outgoing_ids"]
    u_ids = ids[u].tolist()
    if (old_pick["seed"] != SEED or old_pick["active_labels"] != BUDGET
        or old_pick["test_truth_access_count"] != 0 or old_contract["source_checkpoint_sha256"] != anchor
        or old_contract["ordered_labeled_ids_hash"] != stable_hash(ids[l].tolist())
        or old_contract["ordered_pool_ids_hash"] != stable_hash(u_ids)
        or old_contract["selected_ids_ordered_hash"] != stable_hash(historic_ids)
        or len(set(historic_ids)) != 32 or not set(historic_ids) <= set(u_ids)):
        raise ValueError("Historical A0 selection does not bind the same ordered state")

    capture_path = args.replay / "trajectory/capture.json"
    capture = json.loads(capture_path.read_text())
    fit = json.loads(args.replay_fit.read_text())
    parity = json.loads(args.parity.read_text())
    partition = formal_partition(SEED)
    if (capture["training_config"]["split_sha256"] != stable_hash(partition.to_dict("list"))
        or not np.array_equal(partition.loc[partition.role.eq("l0"), "canonical_index"].to_numpy(), l)
        or not np.array_equal(partition.loc[partition.role.eq("u0"), "canonical_index"].to_numpy(), u)
        or len(l) != fit["train_rows"] or capture["best_epoch"] != fit["best_epoch"]
        or capture["epochs_run"] != fit["epochs_run"]
        or capture["best_sha256"] != fit["checkpoint_sha256"]
        or fit["checkpoint_state_hash"] != parity["same_L_state_hash"]
        or not parity["observer_exact_same_device"] or fit["test_labels_used_for_fit_or_checkpoint_selection"]):
        raise ValueError("The inspected capture does not bind the qualified replay and split")

    graphs = torch.load(SOURCE_GRAPH_CACHE, map_location="cpu", weights_only=False)
    atoms, angles = make_label_scrubbed_graphs(features, graphs, prep["scaler"])
    if any(torch.count_nonzero(atoms[int(i)].y) for i in ordered):
        raise ValueError("Non-sentinel truth in CPU trajectory input")
    context = SimpleNamespace(atom=atoms, angle=angles)
    scales = [prep["target_scales"][key] for key in ("V1", "V2")]
    args.output.mkdir(parents=True, exist_ok=False)
    distances = {name: V5_CONFIG["trajectory"][name] for name in
                 ("stage_sketch_width", "a0_sketch_width", "mapping_seed_offset")}
    mapping_seed = distances["mapping_seed_offset"] + SEED
    pd.DataFrame({
        "bank_row": np.arange(len(ordered)), "role": ["L"] * len(l) + ["U"] * len(u),
        "canonical_index": ordered, "sample_id": ids[ordered],
    }).to_csv(args.output / "ordered_rows.csv", index=False)
    stage_rows = []
    for stage in STAGES:
        is_best = stage == "best"
        if is_best:
            path = args.replay / "best.pt"
            byte_hash, tensor_hash = capture["best_sha256"], fit["checkpoint_state_hash"]
        else:
            path = args.replay / f"trajectory/{stage}.pt"
            entry = capture["epochs"][stage.removeprefix("epoch_")]
            byte_hash, tensor_hash = entry["sha256"], entry["state_sha256"]
        if sha256_file(path) != byte_hash:
            raise ValueError(f"Checkpoint bytes changed for {stage}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if (payload["preprocessing"]["target_scales"] != prep["target_scales"]
            or payload["preprocessing"]["scaler"] != prep["scaler"]
            or payload["training_config"] != capture["training_config"]):
            raise ValueError(f"Checkpoint configuration changed for {stage}")
        model = load_predictor_checkpoint(path)
        if state_dict_hash(model) != tensor_hash:
            raise ValueError(f"Checkpoint tensor digest changed for {stage}")
        widths = [distances["stage_sketch_width"]]
        if is_best:
            widths.append(distances["a0_sketch_width"])
        extracted_at = time.perf_counter()
        raw = _cpu_raw(model, context, ordered, [(width, mapping_seed) for width in widths], "chunk", 4)
        extraction_seconds = time.perf_counter() - extracted_at
        for index, width in enumerate(widths):
            name = f"{stage}_{width}.npy"
            file = args.output / name
            bank = raw[width, mapping_seed]
            if bank.shape != (len(ordered), 2, width) or not np.isfinite(bank).all():
                raise ValueError(f"Unexpected CPU q50 bank for {stage}/{width}")
            np.save(file, bank, allow_pickle=False)
            stage_rows.append({
                "stage": stage, "epoch": fit["best_epoch"] if is_best else int(stage.removeprefix("epoch_")),
                "width": width, "checkpoint_sha256": byte_hash, "tensor_sha256": tensor_hash,
                "cpu_extract_seconds": extraction_seconds if index == 0 else 0.0,
                "shared_backward_pass": index > 0, "bank_file": name, "bank_sha256": sha256_file(file),
            })
        print(f"CPU_PHASE1_BANK seed={SEED} {stage} seconds={extraction_seconds:.3f}", flush=True)
    summary = {
        "seed": SEED, "labeled": len(l), "candidates": len(u), "new_fits": 0, "labels_read": 0,
        "heldout_labels_read": 0, "engine": "CPU chunk, four rows", "gpu_qualification": "none",
        "stage_rows": stage_rows, "endpoint_scales": scales, "mapping_seed": mapping_seed,
        "canonical_rows_sha256": sha256_file(args.output / "ordered_rows.csv"),
        "historical_selection_sha256": sha256_file(args.historical_selection),
        "historical_a0_ids": historic_ids, "historical_a0_source_sha256": anchor,
        "capture_sha256": sha256_file(capture_path), "replay_fit_receipt_sha256": sha256_file(args.replay_fit),
        "replay_parity_sha256": sha256_file(args.parity),
        "replay_matches_historical_source_checkpoint": parity["archive_state_exact"],
        "replay_passes_historical_refit_gate": parity["historical_refit_threshold_sensitivity"]["passed"],
        "same_device_observer_exact": parity["observer_exact_same_device"],
        "cpu_wall_seconds": time.perf_counter() - started, "packages": package_versions(),
    }
    (args.output / "extraction_receipt.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("historical", "replay", "replay-fit", "parity", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--historical-selection", type=Path, default=DEFAULT_SELECTION)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(2):
        extract(args)


if __name__ == "__main__":
    main()
