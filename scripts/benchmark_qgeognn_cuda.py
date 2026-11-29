"""Benchmark one frozen Random or Hybrid32 research round in an isolated directory."""

import argparse
import json
import math
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from src.qgeognn_al.active_learning_v2 import coverage, runner, sequential_acquisition, sequential_runner
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.active_learning_v2.sequential_protocol import package_versions
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.data import qg
from src.qgeognn_al.models import load_predictor_checkpoint
from src.qgeognn_al.training import predictor

seq = sequential_runner
COMMIT = "a419ea75e7894004aef393cb3734a7ae5e1356a1"
FROZEN_ROUND = 21


class BenchmarkContext(seq.SequentialSeedContext):
    epochs: int

    def training_config(self, member=0):
        config = super().training_config(member)
        config["maximum_epochs"] = self.epochs
        return config


def move_model(model, device):
    model.to(device)
    # Historical RBF centers are fixed, unregistered views. Moving the model
    # handles trainable gamma and weights but cannot move these fixed values.
    for module in model.modules():
        if isinstance(module, qg.RBF) and module.centers.device != device:
            module.centers = module.centers.detach().to(device)
    return model


def load_frozen_state(seed, method, context, protocol):
    directory = seq.STUDY / "runtime" / f"seed_{seed}" / method / f"round_{FROZEN_ROUND:02d}"
    contract = seq._json(directory / "input_contract.json")
    labeled = np.load(directory / "labeled_indices.npy", allow_pickle=False)
    unlabeled = np.load(directory / "unlabeled_indices.npy", allow_pickle=False)
    labeled_ids = context.ids(labeled)
    unlabeled_ids = context.ids(unlabeled)
    if (
        len(labeled) != seq.FINAL_ACTIVE_LABELS or len(unlabeled) != seq.OUTER_TRAIN_ROWS - len(labeled)
        or set(labeled) & set(unlabeled) or set(np.r_[labeled, unlabeled]) != set(context.outer)
        or not np.array_equal(labeled[:len(context.roles["l0"])], context.roles["l0"])
        or contract["outer_seed"] != seed or contract["method"] != method or contract["round"] != FROZEN_ROUND
        or contract["preregistration_commit"] != COMMIT or contract["test_truth_access_count"] != 0
        or contract["training_config"]["split_sha256"] != stable_hash(context.partition.to_dict("list"))
        or contract["ordered_L_t_hash"] != stable_hash(labeled_ids)
        or contract["ordered_U_t_hash"] != stable_hash(unlabeled_ids)
        or contract["L_t_ids_hash"] != ids_hash(labeled_ids) or contract["U_t_ids_hash"] != ids_hash(unlabeled_ids)
        or contract["endpoint_scales"] != context.preprocessing["target_scales"]
        or protocol["training"] != {key: contract["training_config"][key] for key in protocol["training"]}
    ):
        raise RuntimeError("benchmark state differs from the frozen round contract")
    store = context.new_method_store()
    store.freeze_acquisitions(labeled_ids[len(context.roles["l0"]):])
    return labeled, unlabeled, store.reveal(labeled_ids, "after_acquisition_fit"), store.audit


def run_benchmark(args):
    run_started = time.perf_counter()
    run_cpu_started = time.process_time()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda:0" if args.device == "cuda" else args.device)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.set_device(device)
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")

    print(f"Preparing {args.method}/{args.seed} on {device}", flush=True)
    protocol = seq._json(seq.STUDY / "protocol.json")
    if protocol["source_sha256"] != sha256_file(seq.SOURCE_DATA) or (
        protocol["graph_cache_sha256"] != sha256_file(seq.SOURCE_GRAPH_CACHE)
    ):
        raise RuntimeError("canonical source or graph cache SHA256 differs")
    partition = seq._partition(args.seed)
    context = BenchmarkContext(args.seed, partition, output / "context", COMMIT)
    context.epochs = args.epochs
    labeled, unlabeled, truth, label_audit = load_frozen_state(args.seed, args.method, context, protocol)
    setup_seconds = time.perf_counter() - run_started

    original_loaders = predictor.loader_pair
    original_predict = predictor.predict
    original_train = runner.train_source
    fit_timings = []

    def batch_loaders(atom, angle, indices, batch_size=2048):
        loaders = original_loaders(atom, angle, indices, batch_size)
        # The frozen validation reader consumes canonical_position via NumPy.
        # It is row identity metadata and never enters the model.
        return tuple(
            (batch.to(device, *(key for key in batch.keys() if key != "canonical_position")) for batch in loader)
            for loader in loaders
        )

    def load_for_device(path):
        return move_model(load_predictor_checkpoint(path), device)

    def timed_train(model, *fit_args, **fit_kwargs):
        model = move_model(model, device)
        parameter = next(model.parameters())
        start_parameter = parameter.detach().clone()
        config = fit_args[-2]
        progress_path = fit_args[-1].with_name("training_progress.json")
        counts = []
        previous = time.perf_counter()
        started = previous

        def timed_predict(*predict_args, **predict_kwargs):
            nonlocal previous
            result = original_predict(*predict_args, **predict_kwargs)
            now = time.perf_counter()
            counts.append(now - previous)
            previous = now
            return result

        def progress(epoch):
            record = {**epoch, "training_seed": config["seed"],
                      "elapsed_seconds": time.perf_counter() - started}
            predictor.atomic_json(progress_path, record)
            print(json.dumps(record), flush=True)

        with patch.object(predictor, "predict", timed_predict):
            history, best_epoch = original_train(model, *fit_args, **fit_kwargs,
                                                progress=progress if args.progress else None)
        update = (parameter.detach() - start_parameter).abs().max().item()
        if not math.isfinite(update) or update == 0 or len(history) != len(counts):
            raise RuntimeError("Adam did not update the sampled parameter or epoch timing missed a step")
        record = {
            "training_seed": config["seed"], "epochs": len(history), "best_epoch": best_epoch,
            "epoch_wall_seconds_through_validation_prediction": counts,
            "train_validation_checkpoint_seconds": time.perf_counter() - started,
            "first_parameter_max_abs_update": update,
        }
        fit_timings.append(record)
        predictor.atomic_json(output / "fit_timings.json", fit_timings)
        print(json.dumps(record), flush=True)
        return history, best_epoch

    config = context.training_config()
    round_started = time.perf_counter()
    with (
        patch.object(predictor, "loader_pair", batch_loaders),
        patch.object(runner, "loader_pair", batch_loaders),
        patch.object(coverage, "loader_pair", batch_loaders),
        patch.object(runner, "train_source", timed_train),
        patch.object(runner, "load_predictor_checkpoint", load_for_device),
        patch.object(seq, "load_predictor_checkpoint", load_for_device),
        patch.object(sequential_acquisition, "ACQUISITION_ROUNDS", 36),
    ):
        main_started = time.perf_counter()
        fit = context.fit(method=args.method, round_index=FROZEN_ROUND, labeled_indices=labeled,
                          labeled_truth=truth, runtime=output / "model")
        main_seconds = time.perf_counter() - main_started
        acquisition_started = time.perf_counter()
        selected, acquisition, extra_fits = seq._acquire_next(
            context, args.method, FROZEN_ROUND, labeled, unlabeled, truth, fit, output,
        )
        acquisition_seconds = time.perf_counter() - acquisition_started
    round_seconds = time.perf_counter() - round_started
    if len(selected) != seq.BATCH_SIZE or not set(selected) <= set(context.ids(unlabeled)):
        raise RuntimeError("benchmark acquisition violated the frozen batch or pool contract")

    parity = None
    if args.check_parity:
        ckpt = output / "model/best.pt"
        cpu = load_predictor_checkpoint(ckpt)
        other = load_for_device(ckpt)
        indices = context.roles["validation"]
        cpu_values, cpu_order = runner.predict_outputs(cpu, context.atom, context.angle, indices)
        with patch.object(runner, "loader_pair", batch_loaders):
            device_values, device_order = runner.predict_outputs(other, context.atom, context.angle, indices)
        np.testing.assert_array_equal(cpu_order, device_order)
        difference = np.abs(cpu_values - device_values)
        parity = {
            "cpu_and_device_same_checkpoint_validation_rows": len(indices),
            "max_abs_difference": float(difference.max()), "mean_abs_difference": float(difference.mean()),
            "rtol": 3e-4, "atol": 3e-4,
            "within_tolerance": bool(np.allclose(device_values, cpu_values, rtol=3e-4, atol=3e-4)),
        }
    system = resource.getrusage(resource.RUSAGE_SELF)
    report = {
        "scope": "isolated frozen L1005 workload; no formal trajectory was extended",
        "method": args.method, "seed": args.seed, "source_round": FROZEN_ROUND,
        "training_config": config, "device": str(device), "cpu_threads": torch.get_num_threads(),
        "source_sha256": protocol["source_sha256"], "graph_cache_sha256": protocol["graph_cache_sha256"],
        "package_versions": package_versions(), "python": sys.version.split()[0],
        "setup_seconds": setup_seconds, "main_fit_wall_seconds": main_seconds,
        "acquisition_wall_seconds": acquisition_seconds, "round_wall_seconds": round_seconds,
        "end_to_end_wall_seconds": time.perf_counter() - run_started,
        "cpu_process_seconds": time.process_time() - run_cpu_started,
        "peak_process_rss_bytes": system.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        "main_fit": fit, "additional_fits": extra_fits, "fit_timings": fit_timings,
        "selected_count": len(selected), "acquisition_contract_input": acquisition["input"],
        "label_access_audit": label_audit, "same_checkpoint_cpu_device_parity": parity,
    }
    if is_cuda:
        report.update({
            "cuda_device_name": torch.cuda.get_device_name(device),
            "cuda": torch.version.cuda, "tf32_matmul": torch.backends.cuda.matmul.fp32_precision,
            "tf32_cudnn": torch.backends.cudnn.fp32_precision,
            "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved(device),
        })
    predictor.atomic_json(output / "benchmark.json", report)
    print(f"BENCHMARK_RESULT {output / 'benchmark.json'}", flush=True)
    if parity is not None and not parity["within_tolerance"]:
        raise RuntimeError("same-checkpoint CPU/device validation predictions exceed the specified tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("random", "hybrid"), default="random")
    parser.add_argument("--seed", type=int, choices=seq.CONFIRMATION_SEEDS, required=True)
    parser.add_argument("--epochs", type=int, choices=range(1, 1001), metavar="1..1000", default=3)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--check-parity", action="store_true")
    parser.add_argument("--progress", action="store_true", help="save fit progress at epoch 1 and every 10 epochs")
    parser.add_argument("--output", type=Path, required=True)
    run_benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
