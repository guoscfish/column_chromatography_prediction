"""Run an isolated QGeoGNN B32 CUDA trajectory on the frozen 4g row split."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch
from uuid import uuid4

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from scripts.benchmark_qgeognn_cuda import move_model
from src.qgeognn_al.active_learning_v2 import coverage, runner, sequential_acquisition
from src.qgeognn_al.active_learning_v2 import sequential_protocol as protocol
from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.benchmark_protocol import TRAINING_CONFIG
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.models import load_predictor_checkpoint
from src.qgeognn_al.training import predictor


ROOT = Path(__file__).resolve().parents[2]
PREREGISTRATION_COMMIT = "a419ea75e7894004aef393cb3734a7ae5e1356a1"
METHODS = ("random", "hybrid", "cw_lcmd")
ROUNDS = 36
DATA_STUDY = ROOT / "studies/active_learning/qgeognn_v2_row_random_hybrid_to1485_20261122"


def utc():
    return datetime.now(timezone.utc).isoformat()


def frozen_inputs():
    historic = seq._json(protocol.STUDY / "protocol.json")
    splits = seq._json(protocol.STUDY / "splits/split_manifest.json")
    expected = {
        "confirmation_seeds": list(protocol.CONFIRMATION_SEEDS),
        "batch_size": protocol.BATCH_SIZE,
        "active_label_budgets": list(protocol.ACTIVE_LABEL_BUDGETS),
        "initial_active_labels": 333,
        "initial_pool_rows": 2997,
        "outer_train_rows": 3330,
        "validation_rows": 416,
        "test_rows": 417,
        "ensemble_K": 3,
        "hybrid_shortlist_fraction": 0.25,
        "target_scales": "original_L0_population_std_ddof_0_fixed_for_trajectory",
        "training": TRAINING_CONFIG,
        "source_sha256": sha256_file(seq.SOURCE_DATA),
        "graph_cache_sha256": sha256_file(seq.SOURCE_GRAPH_CACHE),
    }
    if any(historic.get(key) != value for key, value in expected.items()):
        raise RuntimeError("frozen data or sequential protocol changed")
    if splits["protocol_hash"] != stable_hash(historic) or splits["source_sha256"] != historic["source_sha256"]:
        raise RuntimeError("split manifest is not bound to frozen protocol")
    core = protocol.code_hashes()
    if core.keys() != historic["code_hashes"].keys():
        raise RuntimeError("frozen sequential code inventory changed")
    changed = {name for name, digest in core.items() if digest != historic["code_hashes"][name]}
    if changed - {"src/qgeognn_al/active_learning_v2/gradient_features.py"}:
        raise RuntimeError(f"frozen sequential code changed: {sorted(changed)}")
    continuation = seq._json(DATA_STUDY / "protocol_audit.json")
    if continuation["training"] != TRAINING_CONFIG or continuation["budgets"] != [
        333 + protocol.BATCH_SIZE * round_index for round_index in range(ROUNDS + 1)
    ]:
        raise RuntimeError("local continuation training or final-budget contract changed")
    for name, digest in continuation["shared_training_code_hashes"].items():
        if sha256_file(ROOT / name) != digest:
            raise RuntimeError(f"historical shared training source changed: {name}")
    current = protocol.package_versions()
    if {**current, "torch": current["torch"].split("+", 1)[0]} != historic["packages"]:
        raise RuntimeError(f"scientific package versions differ: {current}")
    if not current["torch"].endswith("+cu128") or torch.version.cuda != "12.8":
        raise RuntimeError(f"expected the qualified CUDA 12.8 PyTorch build: {current['torch']}")
    return historic, current


def configure_device():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("assign exactly one visible CUDA GPU to each worker")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    return device


@contextmanager
def cuda_adapter(device):
    """Use the qualified device transfer while retaining the frozen training loop."""
    loader = predictor.loader_pair
    predictor_eval = predictor.predict
    train = runner.train_source

    def batches(atom, angle, indices, batch_size=2048):
        # The validation support consumes canonical_position as NumPy metadata.
        return tuple(
            (batch.to(device, *(key for key in batch.keys() if key != "canonical_position")) for batch in stream)
            for stream in loader(atom, angle, indices, batch_size)
        )

    def checkpoint(path):
        return move_model(load_predictor_checkpoint(path), device)

    def timed_train(model, *args, **kwargs):
        model = move_model(model, device)
        parameter = next(model.parameters())
        initial = parameter.detach().clone()
        path = Path(args[-1]).parent
        config = args[-2]
        torch.cuda.reset_peak_memory_stats(device)
        started = previous = time.perf_counter()
        seconds = []

        def timed_predict(*eval_args, **eval_kwargs):
            nonlocal previous
            predicted = predictor_eval(*eval_args, **eval_kwargs)
            now = time.perf_counter()
            seconds.append(now - previous)
            previous = now
            return predicted

        def progress(epoch):
            record = {**epoch, "fit": str(path), "training_seed": config["seed"],
                      "elapsed_seconds": time.perf_counter() - started}
            predictor.atomic_json(path / "training_progress.json", record)
            print(json.dumps(record), flush=True)

        with patch.object(predictor, "predict", timed_predict):
            history, best = train(model, *args, **kwargs, progress=progress)
        update = (parameter.detach() - initial).abs().max().item()
        if not math.isfinite(update) or update == 0 or len(history) != len(seconds):
            raise RuntimeError("fit failed to update the sampled parameter or report every epoch")
        record = {
            "epochs": len(history),
            "best_epoch": best,
            "epoch_seconds_through_validation": seconds,
            "training_validation_checkpoint_seconds": time.perf_counter() - started,
            "first_parameter_max_abs_update": update,
            "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved(device),
        }
        predictor.atomic_json(path / "timing.json", record)
        return history, best

    with ExitStack() as stack:
        for module in (predictor, runner, coverage):
            stack.enter_context(patch.object(module, "loader_pair", batches))
        for module in (runner, seq):
            stack.enter_context(patch.object(module, "load_predictor_checkpoint", checkpoint))
        stack.enter_context(patch.object(runner, "train_source", timed_train))
        yield


def restore_rounds(output, rounds_directory, rounds):
    """Verify completed rounds before reopening, retaining any unsealed attempt."""
    completed = []
    if not rounds_directory.exists():
        return completed
    expected_names = {f"round_{number:02d}" for number in range(rounds + 1)}
    for directory in sorted(rounds_directory.glob("round_*")):
        if directory.name not in expected_names:
            raise RuntimeError(f"unexpected round directory: {directory}")
        receipt = directory / "contract.json"
        if receipt.exists():
            if directory.name != f"round_{len(completed):02d}":
                raise RuntimeError(f"completed rounds are not a contiguous prefix: {directory}")
            record = seq._json(receipt)
            seq._verify_round_artifacts(directory, record)
            completed.append(record["input"]["round"])
        else:
            archive = output / "interrupted_rounds" / f"{directory.name}_{uuid4().hex}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            directory.rename(archive)
            print(f"Archived unsealed round: {archive}", flush=True)
    return completed


def run_contract(args, packages, rounds, device):
    tracked = {
        Path(__file__), ROOT / "scripts/benchmark_qgeognn_cuda.py",
        ROOT / "application/QGeoGNN.py", ROOT / "application/utils.py",
        DATA_STUDY / "protocol_audit.json",
        protocol.STUDY / "protocol.json",
        protocol.STUDY / "splits/split_manifest.json",
        protocol.STUDY / "splits" / f"row_seed_{args.seed}.csv",
        *protocol.sequential_code_paths(),
        *(ROOT / "src/qgeognn_al").rglob("*.py"),
    }
    if args.method == "cw_lcmd":
        tracked.add(Path(__file__).with_name("qgeognn_cuda_cw_lcmd.py"))
    gpu = torch.cuda.get_device_properties(device)
    return {
        "kind": "isolated_cuda_qualification" if args.qualification else "formal_cuda_three_methods",
        "method": args.method,
        "outer_seed": args.seed,
        "run_id": args.output.name,
        "git_head": args.git_head,
        "code_and_config_sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in sorted(tracked)},
        "canonical_source_sha256": sha256_file(seq.SOURCE_DATA),
        "canonical_graph_cache_sha256": sha256_file(seq.SOURCE_GRAPH_CACHE),
        "reference_preregistration_commit": PREREGISTRATION_COMMIT,
        "training": TRAINING_CONFIG,
        "reference_initial_L": "common_original_L333_per_seed",
        "selection_rounds": rounds,
        "budgets": [333 + protocol.BATCH_SIZE * index for index in range(rounds + 1)],
        "batch_size": protocol.BATCH_SIZE,
        "python": sys.version.split()[0],
        "packages": packages,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device_name": gpu.name,
        "device_capability": list(torch.cuda.get_device_capability(device)),
        "float32_precision": "ieee",
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "label_policy": "test_truth_only_after_all_15_trajectories_frozen",
    }


def run(args):
    _, packages = frozen_inputs()
    device = configure_device()
    output = args.output.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("place formal outputs outside the synchronized source workspace")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch = run_contract(args, packages, args.rounds, device)
        seq._write_json_once(output / "run_contract.json", launch)
        context_path = output / "rounds"
        rounds_path = context_path / args.method
        completed = restore_rounds(output, rounds_path, args.rounds)
        attempt = f"{int(time.time())}-{uuid4().hex[:8]}"
        properties = torch.cuda.get_device_properties(device)
        base = {
            "method": args.method,
            "outer_seed": args.seed,
            "pid": os.getpid(),
            "hostname": os.uname().nodename,
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_uuid": str(properties.uuid),
            "started": utc(),
            "argv": sys.argv,
            "attempt": attempt,
            "run_contract_hash": stable_hash(launch),
        }
        predictor.atomic_json(output / "attempts" / f"{attempt}.json", base)

        def status(state, **fields):
            predictor.atomic_json(output / "status.json", {
                **base, "status": state, "completed_rounds": completed, "updated": utc(), **fields,
            })

        source_acquire = seq._acquire_next
        source_write = seq._write_json_once
        source_save_state = seq._save_round_state
        source_round_contract = seq._round_input_contract

        if args.method == "cw_lcmd":
            from scripts.studies.qgeognn_cuda_cw_lcmd import acquire_next as acquire_cw_lcmd

        def acquire(context, method, round_index, labeled, unlabeled, truth, fit, directory):
            started = time.perf_counter()
            if method == "cw_lcmd":
                result = acquire_cw_lcmd(context, round_index, labeled, unlabeled, truth, fit, directory)
            else:
                result = source_acquire(context, method, round_index, labeled, unlabeled, truth, fit, directory)
            if round_index not in completed:
                predictor.atomic_json(directory / "acquisition_timing.json", {
                    "seconds_including_auxiliary_fits": time.perf_counter() - started,
                    "fit_seconds": [row["training_seconds"] for row in result[2]],
                    "selected_ids_count": len(result[0]),
                })
            return result

        def write(path, value):
            source_write(path, value)
            path = Path(path)
            if path.name == "contract.json" and path.parent.parent == rounds_path:
                round_index = value["input"]["round"]
                if round_index not in completed:
                    completed.append(round_index)
                    status("running", latest_completed_budget=333 + protocol.BATCH_SIZE * round_index)
                    print(f"ROUND_FROZEN {args.method} {args.seed} {round_index} {path}", flush=True)

        def save_state(directory, contract, *fields):
            if contract["round"] not in completed:
                status("running", current_round=contract["round"], current_budget=contract["active_label_count"])
            return source_save_state(directory, contract, *fields)

        def input_contract(*parameters):
            record = source_round_contract(*parameters)
            if args.method == "cw_lcmd":
                record["acquisition_config"] = {
                    "batch_size": protocol.BATCH_SIZE,
                    "cw_lcmd": "historical_cw_transformed_full_network_CountSketch_and_corrected_LCMD",
                }
            return record

        status("starting")
        try:
            partition = seq._partition(args.seed)
            context = seq.SequentialSeedContext(args.seed, partition, context_path, PREREGISTRATION_COMMIT)
            context.device = device
            budgets = tuple(launch["budgets"])
            with cuda_adapter(device), ExitStack() as stack:
                for name, value in (
                    ("ACQUISITION_ROUNDS", args.rounds),
                    ("ACTIVE_LABEL_BUDGETS", budgets),
                    ("FINAL_ACTIVE_LABELS", budgets[-1]),
                    ("METHODS", METHODS),
                    ("_acquire_next", acquire),
                    ("_save_round_state", save_state),
                    ("_round_input_contract", input_contract),
                    ("_write_json_once", write),
                ):
                    stack.enter_context(patch.object(seq, name, value))
                stack.enter_context(patch.object(protocol, "ACTIVE_LABEL_BUDGETS", budgets))
                stack.enter_context(patch.object(sequential_acquisition, "ACQUISITION_ROUNDS", args.rounds))
                trajectory = seq.run_method_trajectory(context, args.method)
            seq._write_json_once(output / "trajectory.json", trajectory)
        except BaseException as exc:
            status("failed", error=str(exc))
            raise
        status("complete")
        print(f"TRAJECTORY_FROZEN {args.method} {args.seed} {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, choices=protocol.CONFIRMATION_SEEDS, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--git-head", required=True)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--qualification", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.git_head):
        parser.error("--git-head must be the local full Git commit hash")
    if not 1 <= args.rounds <= ROUNDS or (args.rounds != ROUNDS and not args.qualification):
        parser.error("formal runs require the full 36 acquisitions; shorter qualification uses --qualification")
    run(args)


if __name__ == "__main__":
    main()
