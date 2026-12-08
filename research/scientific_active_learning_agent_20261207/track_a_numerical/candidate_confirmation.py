"""Confirm the original training-aware B32 screen at the same two origins."""

from __future__ import annotations

import argparse
from itertools import product
import os
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import method_screen, pilot, training_aware
from .candidate_refit import METHOD
from ..track_b_purellm import runner as common
from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127 import run_cuda as cuda
from studies.active_learning.numerical_al_v2_20261127.states import PREREG, check_inputs


SEEDS = (887, 2357, 6101, 12203)
ORIGINS = {333: "common_L333_Current_U", 525: "historical_A7_M2_L525_handoff_IVR"}


def case_root(output, seed, budget):
    return output / f"seed_{seed}" / f"L{budget}"


def endpoints(args, seed, budget):
    if budget == 333:
        path = args.n0 / "trajectories" / f"N0-{seed}"
        return path / "round_00", path / "round_01"
    path = args.task_b / "rounds" / f"handoff_ivr-{seed}"
    return path / "round_06", path / "round_07"


def source_code_hashes():
    return {Path(module.__file__).name: sha256_file(Path(module.__file__))
            for module in (method_screen, pilot, training_aware)}


def _bound_support(directory, fit, partition):
    def read(kind):
        path = directory / f"{kind}_indices.npy"
        pilot.require(sha256_file(path) == fit["files"][path.name], f"Unbound L/U input {path}")
        return np.load(path, allow_pickle=False)

    labeled, pool = read("labeled"), read("unlabeled")
    outer = partition.loc[partition.role.isin(("l0", "u0")), "canonical_index"].to_numpy()
    initial = partition.loc[partition.role.eq("l0"), "canonical_index"].to_numpy()
    pilot.require(
        np.array_equal(np.sort(np.r_[labeled, pool]), np.sort(outer))
        and np.array_equal(labeled[:333], initial)
        and stable_hash(partition.sample_id.iloc[labeled].tolist()) == fit["labeled_ids_hash"]
        and stable_hash(partition.sample_id.iloc[pool].tolist()) == fit["pool_ids_hash"],
        f"The archive does not bind the legal ordered L/U at {directory}",
    )
    return labeled, pool


def bound_source(args, seed, budget, partition):
    """Validate both receipt paths and L/U without loading development predictions or labels."""
    before, after = endpoints(args, seed, budget)
    references = {
        "source_fit": before / "fit_receipt.json", "outcome_fit": after / "fit_receipt.json",
        "selection": before / "selection_receipt.json", "reveal": before / "reveal_receipt.json",
    }
    source, outcome, selected, reveal = (pilot.read(path) for path in references.values())
    binding = {key: sha256_file(path) for key, path in references.items()}
    old_l, old_u = _bound_support(before, source, partition)
    new_l, new_u = _bound_support(after, outcome, partition)
    ids = selected["outgoing_ids"]
    picked = old_u[pilot.cuda_locations(ids, partition.sample_id.iloc[old_u].tolist())]
    method = "current_ivr" if budget == 333 else "handoff_ivr"
    pilot.require(
        all(row["seed"] == seed and row["method"] == method and row["test_truth_access_count"] == 0
            for row in (source, outcome, selected, reveal))
        and (source["active_labels"], outcome["active_labels"]) == (budget, budget + 32)
        and selected["fit_receipt_sha256"] == binding["source_fit"]
        and reveal["selection_receipt_sha256"] == binding["selection"]
        and reveal["selected_ids_ordered_hash"] == stable_hash(ids)
        and reveal["label_access"]["acquisitions_frozen"] and reveal["label_access"]["roles"] == "u0"
        and reveal["label_access"]["requested_ids_hash"] == ids_hash(ids)
        and np.array_equal(np.r_[old_l, picked], new_l) and np.array_equal(old_u[~np.isin(old_u, picked)], new_u),
        f"Reference fit and revealed B32 do not bind for seed {seed} at L{budget}",
    )
    if budget == 333:
        v4 = args.v4 / "phase_A" / "rounds" / f"common-current_ivr-{seed}"
        for round_name, record in (("round_00", source), ("round_01", outcome)):
            path = v4 / round_name / "fit_receipt.json"
            old = pilot.read(path)
            pilot.require(
                old["fit"]["checkpoint_sha256"] == record["fit"]["checkpoint_sha256"]
                and old["labeled_ids_hash"] == record["labeled_ids_hash"]
                and old["pool_ids_hash"] == record["pool_ids_hash"]
                and old["test_truth_access_count"] == 0, f"Earlier V4 and N0 have different state: {path}",
            )
            binding[f"v4_{round_name}"] = sha256_file(path)
        v4_selection = v4 / "round_00" / "selection_receipt.json"
        pilot.require(pilot.read(v4_selection)["outgoing_ids"] == ids, "Original V4 and N0 B32 differ")
        binding["v4_selection"] = sha256_file(v4_selection)
    return before, after, source, binding, old_l, old_u, picked


def _screen_choice(record, seed, budget, source, binding, pool, partition):
    screen = record["screen"]
    candidate, = (row for row in screen["methods"] if row["method"] == METHOD)
    positions = np.asarray(candidate["positions"], dtype=int)
    ids = partition.sample_id.iloc[positions].tolist()
    verified = pool[pilot.cuda_locations(ids, partition.sample_id.iloc[pool].tolist())]
    pilot.require(
        record["worker_sha256"] == sha256_file(Path(__file__)) and record["source_code"] == source_code_hashes()
        and record["origin"] == ORIGINS[budget] and record["inputs_sha256"] == binding
        and (screen["seed"], screen["budget"]) == (seed, budget)
        and screen["checkpoint_sha256"] == source["fit"]["checkpoint_sha256"]
        and screen["current_U_labels_read"] == screen["test_labels_read"] == screen["training_fits"] == 0
        and screen["known_L_labels_read"] == budget and screen["pool_rows"] == len(pool)
        and screen["ordered_pool_sha256"] == stable_hash(pool.tolist())
        and np.array_equal(positions, verified), f"Frozen screen differs for seed {seed}, L{budget}",
    )
    return positions, ids


def prepare(args):
    check_inputs()
    derivative_error = method_screen.verify_derivative()
    frame = seq.load_features(seq.SOURCE_DATA)
    graphs = torch.load(seq.SOURCE_GRAPH_CACHE, map_location="cpu", weights_only=False)
    torch.set_num_threads(2)
    with threadpool_limits(2):
        for seed, budget in product(args.seeds, ORIGINS):
            partition = seq._partition(seed)
            before, _, source, binding, _, pool, _ = bound_source(args, seed, budget, partition)
            path = case_root(args.output, seed, budget) / "screen.json"
            if path.is_file():
                record = pilot.read(path)
            else:
                result = method_screen.run_state(
                    {"seed": seed, "budget": budget, "checkpoint_sha256": source["fit"]["checkpoint_sha256"]},
                    before, before / "model/best.pt", frame, graphs, full_pool=True,
                )
                record = {
                    "origin": ORIGINS[budget], "screen": result, "inputs_sha256": binding,
                    "source_code": source_code_hashes(), "worker_sha256": sha256_file(Path(__file__)),
                    "training_loss_derivative_autograd_error": derivative_error,
                }
                _screen_choice(record, seed, budget, source, binding, pool, partition)
                seq._write_json_once(path, record)
            _screen_choice(record, seed, budget, source, binding, pool, partition)
            print(f"SCREEN_SEALED seed {seed} L{budget}", flush=True)


def fit_prepared(args, uuid, packages):
    started = time.perf_counter()
    task_d_contract = pilot.read(args.source / "contract.json")
    pilot.require(packages == task_d_contract["packages"] and common._parity_ok(args, uuid, task_d_contract),
                  "Physical GPU lacks current five-seed training parity")
    jobs = []
    for seed, budget in product(SEEDS, ORIGINS):
        partition = seq._partition(seed)
        before, after, source, binding, labeled, pool, baseline = bound_source(args, seed, budget, partition)
        screen_path = case_root(args.output, seed, budget) / "screen.json"
        picks, ids = _screen_choice(pilot.read(screen_path), seed, budget, source, binding, pool, partition)
        jobs.append({
            "seed": seed, "budget": budget, "before": before, "after": after,
            "labeled": labeled, "baseline": baseline, "picks": picks, "ids": ids,
            "inputs_sha256": binding, "screen_sha256": sha256_file(screen_path),
        })
    design_path = args.output / "design.json"
    seq._write_json_once(design_path, {
        "seed_cohort": list(SEEDS), "origins": {str(key): value for key, value in ORIGINS.items()},
        "method": METHOD, "source_code": source_code_hashes(), "gpu_uuid": uuid,
        "gpu_training_parity_sha256": sha256_file(args.hardware_parity),
        "states": [{key: job[key] for key in ("seed", "budget", "inputs_sha256", "screen_sha256", "ids")}
                   for job in jobs],
        "max_new_fits": 8, "test_truth_access_count": 0, "api_calls": 0, "purpose": "single_round_replication_screen",
    })
    complete = args.output / "completed.json"
    if complete.is_file():
        pilot.require(pilot.read(complete)["design_sha256"] == sha256_file(design_path), "Completion does not match design")
        return
    configurations = {}
    forward = {}
    tolerance = pilot.read(cuda.STUDY / "CUDA_HARDWARE_PARITY_CONFIG.json")
    for job in jobs:
        seed, budget = job["seed"], job["budget"]
        if seed not in configurations:
            configurations[seed] = seq.SequentialSeedContext(seed, seq._partition(seed),
                                                             args.output / f"seed_{seed}/context", PREREG)
        context = configurations[seed]
        for phase, expected in (("before", budget), ("after", budget + 32)):
            archive = pilot.bound_round(job[phase], context, expected)
            record = archive["record"]["fit"]
            payload = torch.load(archive["checkpoint"], map_location="cpu", weights_only=False)
            if phase == "after":
                pilot.require(payload["training_config"] == context.training_config(), "Reference training configuration differs")
            check = pilot.forward_archive(context, archive, tolerance)
            pilot.require(check["passed"], f"Archived q50 fails the original parity bounds for seed {seed} L{expected}")
            forward[f"{seed}/L{budget}/{phase}"] = {**check, "state_sha256": record["checkpoint_state_hash"]}
            job[f"{phase}_archive"] = archive
    seq._write_json_once(args.output / "forward_parity.json", forward)
    evaluated = []
    for job in jobs:
        if time.time() + 150 >= args.deadline_unix:
            break
        seed, budget = job["seed"], job["budget"]
        context = configurations[seed]
        out = case_root(args.output, seed, budget)
        base = job["before_archive"]["arrays"]["validation_predictions"]
        prior = job["after_archive"]["arrays"]["validation_predictions"]
        same_order = np.array_equal(job["picks"], job["baseline"])
        if same_order:
            audit, prediction = job["after_archive"]["record"]["fit"], prior
        else:
            audit, prediction = pilot.fit(context, out / "fit", np.r_[job["labeled"], job["picks"]],
                                          (budget - 333) // 32 + 1)
        result = {
            "seed": seed, "budget": budget, "origin": ORIGINS[budget], "selected_ids": job["ids"],
            "baseline_b32_overlap": len(set(job["picks"]) & set(job["baseline"])),
            "point_metrics": {key: pilot.point(context, values) for key, values in
                              (("start", base), ("current_ivr", prior), ("candidate", prediction))},
            "baseline_checkpoint_sha256": job["after_archive"]["record"]["fit"]["checkpoint_sha256"],
            "candidate_checkpoint_sha256": audit["checkpoint_sha256"],
            "is_archived_baseline_reuse": bool(same_order), "training_seconds": 0 if same_order else audit["training_seconds"],
            "epochs_run": audit["epochs_run"], "best_epoch": audit["best_epoch"], "test_truth_access_count": 0,
        }
        seq._write_json_once(out / "result.json", result)
        evaluated.append(result)
        print(f"REFIT_SEALED seed {seed} L{budget}", flush=True)
    if len(evaluated) == len(jobs):
        seq._write_json_once(complete, {
            "design_sha256": sha256_file(design_path), "gpu_uuid": uuid, "paired_batches": len(evaluated),
            "new_main_fits": sum(not row["is_archived_baseline_reuse"] for row in evaluated),
            "wall_seconds": time.perf_counter() - started, "test_truth_access_count": 0, "api_calls": 0,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "fit"))
    for name in ("n0", "v4", "task-b", "output", "source", "lease-root", "hardware-parity"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(),
                            required=name in ("n0", "v4", "task-b", "output"))
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--deadline-unix", type=int)
    args = parser.parse_args()
    for archive in (args.n0, args.v4, args.task_b, args.source, args.lease_root):
        if archive and (args.output.is_relative_to(archive) or archive.is_relative_to(args.output)):
            parser.error("results must be separate from the original trajectories and device lease")
    if args.phase == "prepare":
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("each CPU shard must contain unique seeds")
        prepare(args)
        return
    if tuple(args.seeds) != SEEDS or any(value is None for value in
                                       (args.source, args.lease_root, args.hardware_parity, args.gpu, args.deadline_unix)):
        parser.error("fit requires the complete registered cohort, hardware parity and a deadline")
    if args.gpu != 1 or time.time() + 150 >= args.deadline_unix:
        parser.error("fit requires GPU 1 and at least 150 seconds until the worker cutoff")
    check_inputs()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    uuid = cuda.bind_cuda_before_runtime(args.gpu)
    pilot.require(args.lease_root.name == uuid, "Physical GPU does not match its lease")
    legacy = cuda.legacy_adapter()
    with cuda.physical_gpu_lease(args.lease_root, args.gpu):
        _, packages = legacy.frozen_inputs()
        device = legacy.configure_device()
        cuda.verified_cuda_uuid(device, uuid)
        with legacy.cuda_adapter(device):
            fit_prepared(args, uuid, packages)


if __name__ == "__main__":
    main()
