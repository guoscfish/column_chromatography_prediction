"""Evaluate selected formal CUDA checkpoints on CPU, with no additional model fits."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np

from src.qgeognn_al.active_learning_v2 import coverage, runner, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .gradients import extract_bank
from .states import CONFIG, PREREG, STUDY, check_inputs, hybrid_anchor_paths, load_model, snapshot


def predict(model, context, positions):
    values, order = runner.predict_outputs(model, context.atom, context.angle, positions, batch_size=128)
    if not np.array_equal(order, positions):
        raise RuntimeError("canonical prediction order drift")
    return values


def capture(context, args, source_round):
    labeled, pool, checkpoint, receipt = snapshot(context, args.anchor_root, source_round)
    output = args.output / f"seed_{context.seed}_round_{source_round:02d}"
    output.mkdir(parents=True, exist_ok=True)
    main = load_model(checkpoint, receipt["checkpoint_state_hash"])
    current = np.r_[labeled, pool]
    started = time.perf_counter()
    latent = coverage.extract_representations(main, context.atom, context.angle, current, batch_size=128)
    validation = context.roles["validation"]
    x = np.r_[pool, validation]
    outputs = [predict(main, context, x)]
    members = [receipt["checkpoint_sha256"]]
    if not source_round:
        for path, audit in hybrid_anchor_paths(context, args.anchor_root, labeled, pool, receipt):
            member = load_model(path, audit["checkpoint_state_hash"])
            outputs.append(predict(member, context, x))
            members.append(audit["checkpoint_sha256"])
    source = {
        "seed": context.seed, "source_round": source_round, "labels": len(labeled), "pool_rows": len(pool),
        "source_receipt_hash": stable_hash(receipt), "source_checkpoint_sha256": members[0],
        "source_checkpoint_state_hash": receipt["checkpoint_state_hash"],
        "L_t_ids_hash": receipt["input"]["L_t_ids_hash"], "U_t_ids_hash": receipt["input"]["U_t_ids_hash"],
        "ordered_L_t_hash": receipt["input"]["ordered_L_t_hash"],
        "ordered_U_t_hash": receipt["input"]["ordered_U_t_hash"],
        "source_data_sha256": context.context_contract["source_sha256"],
        "graph_cache_sha256": context.context_contract["source_graph_cache_sha256"],
        "sequential_code_hash": receipt["input"]["code_hash"],
        "normalization": asdict(context.normalization),
        "endpoint_scales": context.preprocessing["target_scales"],
        "member_checkpoint_sha256": members,
        "prediction_and_latent_seconds": time.perf_counter() - started,
        "cuda_fits_performed": 0, "cpu_fits_performed": 0, "test_truth_access_count": 0,
        "runtime": "CPU inference on CUDA-trained weights",
    }
    arrays = {"labeled": labeled, "pool": pool, "validation": validation,
              "l0_truth": context.l0_truth, "validation_truth": context.validation_truth,
              "predictions": np.stack(outputs), "latent": latent}
    if not source_round:
        arrays["validation_latent"] = coverage.extract_representations(
            main, context.atom, context.angle, validation, batch_size=128
        )
    if args.gradient_mode != "none":
        started = time.perf_counter()
        diagnostic = CONFIG["diagnostics"]
        if args.gradient_mode == "exact-subset":
            sample = diagnostic["exact_gradient_sample"]
            rng = np.random.default_rng(context.seed + sample["row_seed_offset"])
            selected = np.r_[np.sort(rng.choice(labeled, sample["labeled"], replace=False)),
                             np.sort(rng.choice(pool, sample["unlabeled"], replace=False))]
            exact = extract_bank(main, zip(*runner.loader_pair(context.atom, context.angle, selected, 1)), selected)[None]
            arrays["gradient_subset_order"] = selected
            arrays["exact_gradient"] = exact
            arrays["head_gradient"] = extract_bank(
                main, zip(*runner.loader_pair(context.atom, context.angle, selected, 4)),
                selected, head_only=True, engine="chunk")[None]
        else:
            config = CONFIG["acquisition"]["gradient"]
            mapping = (config["sketch_dimension"], context.seed + config["projection_seed_offset"])
            arrays["gradient_sketch"] = extract_bank(
                main, zip(*runner.loader_pair(context.atom, context.angle, current, 1)), current,
                maps=[mapping])[mapping]
        source["gradient_seconds"] = time.perf_counter() - started
    archive = output / "arrays.npz"
    np.savez(archive, **arrays)
    atomic_json(output / "receipt.json", {
        **source, "arrays_sha256": sha256_file(archive),
        "new_code_sha256": {path.name: sha256_file(path) for path in (
            STUDY / "FROZEN_CONFIG.json", STUDY / "states.py", STUDY / "capture_frozen.py", STUDY / "gradients.py")},
    })
    print(f"Frozen {context.seed} round {source_round}: {len(outputs)} members", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=CONFIG["stage_a"]["seeds"], action="append")
    parser.add_argument("--round", type=int, choices=CONFIG["frozen_states"]["random_rounds"], action="append")
    parser.add_argument("--gradient-mode", choices=("none", "exact-subset", "full-sketch"), default="none")
    args = parser.parse_args()
    check_inputs()
    for seed in args.seed or CONFIG["stage_a"]["seeds"]:
        context = seq.SequentialSeedContext(seed, seq._partition(seed), args.output / f"context_{seed}", PREREG)
        for source_round in args.round or CONFIG["frozen_states"]["random_rounds"]:
            capture(context, args, source_round)


if __name__ == "__main__":
    main()
