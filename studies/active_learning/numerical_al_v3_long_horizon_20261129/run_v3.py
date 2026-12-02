"""Execute the continuous validation-only V3 trajectories on the qualified Stage A GPU."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import coverage, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.active_learning_v2.sequential_acquisition import (
    deterministic_random_permutation,
    validate_trajectory_transition,
)
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v2_20261127 import run_cuda as cuda
from ..numerical_al_v2_20261127.run_a100_stage_a import same_uuid
from ..numerical_al_v2_20261127.states import PREREG, check_inputs, load_model


STUDY = Path(__file__).resolve().parent
CONFIG = STUDY / "FROZEN_CONFIG.json"
SEEDS = (157, 887, 2357, 6101, 12203)
METHODS = ("gradient_ivr32", "hybrid", "random", "fixed_chemical32", "core_set32", "cw_lcmd")
PRIORITY_FOUR = METHODS[:4]
BATCH_SIZE = 32
FIRST_BUDGET = 333
FINAL_ROUNDS = {813: 15, 1005: 21}


def now():
    return datetime.now(timezone.utc).isoformat()


def starting_round(method):
    if method not in METHODS:
        raise ValueError(f"unsupported V3 method: {method}")
    return 0 if method == "fixed_chemical32" else 3


def expected_fits(end_round, methods=METHODS):
    main = len(SEEDS) * sum(end_round - starting_round(method) for method in methods)
    auxiliaries = 2 * len(SEEDS) * (end_round - starting_round("hybrid")) if "hybrid" in methods else 0
    return {"main_fits": main, "auxiliary_fits": auxiliaries}


def phase_tasks(end_round, methods=METHODS):
    """Take a complete five-seed turn at one budget before the next method."""
    for round_index in range(end_round):
        for method in methods:
            if round_index >= starting_round(method):
                for seed in SEEDS:
                    yield round_index, method, seed


def verify_frozen_config(stage_a):
    config = seq._json(CONFIG)
    if (
        config["seeds"] != list(SEEDS)
        or config["batch_size"] != BATCH_SIZE
        or config["common_initial_labels"] != FIRST_BUDGET
        or config["v2_config_sha256"] != sha256_file(cuda.STUDY / "FROZEN_CONFIG.json")
        or config["methods"] != [
            {"id": method, "start_labels": FIRST_BUDGET + BATCH_SIZE * starting_round(method),
             "auxiliary_fits_per_new_batch": 2 if method == "hybrid" else 0}
            for method in METHODS
        ]
        or config["phase_1"] != {"terminal_labels": 813, "new_main_fit_limit": 375, "new_auxiliary_fit_limit": 120}
        or config["phase_2"] != {"terminal_labels": 1005, "new_main_fit_limit": 180, "new_auxiliary_fit_limit": 60,
                                 "resource_priority_methods": list(PRIORITY_FOUR)}
        or config["later_l1485_launch_authorized"] is not False
        or config["cuda"]["preferred_model"] != stage_a["gpu"]
        or not same_uuid(config["cuda"]["preferred_uuid"], stage_a["gpu_uuid"])
        or config["cuda"]["allow_unqualified_device"] is not False
        or config["cuda"]["exclusive_physical_gpu"] is not True
    ):
        raise RuntimeError("V3 frozen policy disagrees with the executable worklist or verified hardware")


def verify_chemical_qualification():
    path = STUDY / "chemical_diagnostics" / "receipt.json"
    receipt = seq._json(path)
    source = STUDY / "fixed_chemical.py"
    source_name = str(source.relative_to(STUDY.parents[2]))
    if (
        receipt["source_sha256"] != sha256_file(seq.SOURCE_DATA)
        or receipt["source_code_and_records_sha256"].get(source_name) != sha256_file(source)
        or [entry["seed"] for entry in receipt["verified_L333_bindings"]] != list(SEEDS)
        or receipt["frozen_scale_states"] != 20
        or receipt["methods_per_L333_state"] != 7
        or any(receipt[key] != 0 for key in ("new_model_fits", "new_label_reveals", "test_truth_reads", "new_paid_api_calls"))
    ):
        raise RuntimeError("Fixed Chemical offline qualification does not bind the production selector")
    return sha256_file(path)


def verify_release_paths(output, stage_a, anchor_root, lease_root):
    for protected in (stage_a, anchor_root, lease_root, STUDY):
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError(f"output overlaps a protected input: {protected}")


def phase_one_gate(output, review_path):
    completion_path = output / "phase_1_completed.json"
    if review_path is None or not completion_path.is_file():
        raise RuntimeError("L1005 requires the complete L813 cohort and an explicit Phase 1 review")
    review = seq._json(review_path)
    completion = seq._json(completion_path)
    if (
        review.get("decision") != "CONTINUE_TO_L1005"
        or review.get("phase_1_completed_sha256") != sha256_file(completion_path)
        or review.get("frozen_config_sha256") != sha256_file(CONFIG)
        or review.get("test_truth_access_count") != 0
        or completion.get("target") != 813
        or completion.get("trajectories") != 30
        or completion.get("test_truth_access_count") != 0
        or any(completion.get(key) != value for key, value in expected_fits(15).items())
    ):
        raise RuntimeError("Phase 1 review does not authorize this L1005 continuation")
    all_keys = {f"{method}-{seed}" for method in METHODS for seed in SEEDS}
    terminal = completion["terminal_fit_receipts_sha256"]
    if set(terminal) != all_keys or any(
        sha256_file(output / "rounds" / key / "round_15" / "fit_receipt.json") != digest
        for key, digest in terminal.items()
    ):
        raise RuntimeError("an L813 fit receipt differs from the reviewed Phase 1 cohort")
    return sha256_file(review_path)


def files_under(root, subtree=None):
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted((subtree or root).rglob("*"))
        if path.is_file()
    }


def verify_files(directory, files):
    if any(not (directory / name).resolve().is_relative_to(directory.resolve()) for name in files):
        raise RuntimeError(f"file receipt escaped its round directory: {directory}")
    seq._assert_protected(directory, files)


def b32_positions(ids, pool_ids):
    if len(ids) != BATCH_SIZE or len(set(ids)) != BATCH_SIZE or len(pool_ids) != len(set(pool_ids)):
        raise RuntimeError("expected one ordered, unique B32 from a unique current U")
    positions = {sample_id: position for position, sample_id in enumerate(pool_ids)}
    if not set(ids) <= positions.keys():
        raise RuntimeError("acquisition contains a row outside this trajectory's current U")
    return np.asarray([positions[sample_id] for sample_id in ids], dtype=int)


def seal_attempt(path, archive_root, reason, preserve=()):
    """Archive all interrupted bytes and restore only complete reusable fits."""
    archive_root.mkdir(parents=True, exist_ok=True)
    archive = archive_root / f"{path.name}-{uuid4().hex}"
    path.rename(archive)
    atomic_json(archive / "attempt_receipt.json", {
        "reason": reason,
        "archived_utc": now(),
        "complete_fit_directories_reused": [str(relative) for relative in preserve],
    })
    for relative in preserve:
        shutil.copytree(archive / relative, path / relative)


@dataclass
class Trajectory:
    method: str
    context: seq.SequentialSeedContext
    root: Path
    anchor_root: Path
    admitted: dict

    def __post_init__(self):
        self.round = starting_round(self.method)
        self.labeled, self.pool = self.admitted["labeled"], self.admitted["pool"]
        self.store = self.context.new_method_store()
        self.truth = self.context.l0_truth.copy()
        self.revealed = self.context.ids(self.labeled[len(self.truth):])
        self.main_fits = 0
        self.auxiliary_fits = 0
        self.run_selection_seconds = 0.0
        self.run_fit_seconds = 0.0
        self.base_fit = self.admitted["fit"]
        self.permutation = None
        if self.method == "random":
            self.permutation = deterministic_random_permutation(
                self.context.ids(self.context.roles["u0"]), self.seed,
            )
            if list(self.permutation[:BATCH_SIZE * self.round]) != self.revealed:
                raise RuntimeError("admitted Random anchor disagrees with the original nested permutation")
        self.root.mkdir(parents=True, exist_ok=True)
        seq._write_json_once(self.root / "source.json", {
            "method": self.method,
            "seed": self.seed,
            "round": self.round,
            "source_receipt_sha256": self.admitted["source_receipt_sha256"],
            "labeled_ids_hash": stable_hash(self.context.ids(self.labeled)),
            "pool_ids_hash": stable_hash(self.context.ids(self.pool)),
            "checkpoint_sha256": self.base_fit["checkpoint_sha256"],
            "checkpoint_state_hash": self.base_fit["checkpoint_state_hash"],
            "random_permutation": list(self.permutation or ()),
            "target_scales": self.context.preprocessing["target_scales"],
            "training": self.context.training_config(0),
            "context_hash": stable_hash(self.context.context_contract),
            "previous_rounds": self.admitted["previous_rounds"],
            "test_truth_access_count": 0,
        })
        if self.revealed:
            self.store.freeze_acquisitions(self.revealed)
            self.truth = np.vstack((self.truth, self.store.reveal(self.revealed, "after_acquisition_fit")))

    @property
    def seed(self):
        return self.context.seed

    @property
    def id(self):
        return f"{self.method}-{self.seed}"

    @property
    def directory(self):
        return self.root / f"round_{self.round:02d}"

    def round_identity(self):
        return {
            "method": self.method,
            "seed": self.seed,
            "round": self.round,
            "active_labels": len(self.labeled),
            "labeled_ids_hash": stable_hash(self.context.ids(self.labeled)),
            "pool_ids_hash": stable_hash(self.context.ids(self.pool)),
            "test_truth_access_count": 0,
        }

    def verify_identity(self, record):
        if any(record.get(key) != value for key, value in self.round_identity().items()):
            raise RuntimeError(f"{self.id} round {self.round} disagrees with reconstructed ordered L/U")

    def checkpoint(self):
        return self.directory / "model/best.pt"

    def verify_fit(self, record):
        self.verify_identity(record)
        verify_files(self.directory, record["files"])
        for name, rows in (
            ("labeled_indices", self.labeled), ("unlabeled_indices", self.pool),
            ("validation_indices", self.context.roles["validation"]),
        ):
            if not np.array_equal(np.load(self.directory / f"{name}.npy", allow_pickle=False), rows):
                raise RuntimeError(f"{self.id} has different persisted {name}")
        self.verify_fit_binding(record["fit"])

    def verify_fit_binding(self, fit):
        if self.method == "fixed_chemical32" and self.round == 0:
            train_hash = fit["input"]["L_t_ids_hash"]
            validation_matches = self.context.training_config(0) == fit["input"]["training_config"]
        else:
            train_hash = fit["train_ids_hash"]
            validation_matches = fit["validation_ids_hash"] == ids_hash(self.context.ids(self.context.roles["validation"]))
        if (
            sha256_file(self.checkpoint()) != fit["checkpoint_sha256"]
            or fit["initialization_hash"] != self.base_fit["initialization_hash"]
            or fit["initialization_seed"] != self.base_fit["initialization_seed"]
            or train_hash != ids_hash(self.context.ids(self.labeled))
            or not validation_matches
        ):
            raise RuntimeError(f"{self.id} checkpoint or fixed training support mismatch")

    def fit_current(self):
        round_root = self.directory
        receipt = round_root / "fit_receipt.json"
        if receipt.is_file():
            record = seq._json(receipt)
            self.verify_fit(record)
            return record
        if (round_root / "selection_receipt.json").exists():
            raise RuntimeError("sealed selection exists without its source fit receipt")
        if (round_root / "acquisition_artifacts").exists():
            raise RuntimeError("unsealed fit has unexpected acquisition artifacts")
        round_root.mkdir(parents=True, exist_ok=True)
        model_dir = round_root / "model"
        started = time.perf_counter()
        anchor = self.round == starting_round(self.method)
        if anchor:
            model_dir.mkdir(exist_ok=True)
            checkpoint = self.checkpoint()
            if not checkpoint.exists():
                temporary = model_dir / f".checkpoint-{uuid4().hex}.tmp"
                shutil.copyfile(self.admitted["checkpoint"], temporary)
                temporary.replace(checkpoint)
            fit = self.base_fit
        else:
            if cuda.fit_recovery_status(model_dir) == "partial":
                seal_attempt(model_dir, self.root / "attempts" / round_root.name, "partial_main_fit")
            fit = self.context.fit(
                method=self.method, round_index=self.round, labeled_indices=self.labeled,
                labeled_truth=self.truth, runtime=model_dir,
                prediction_indices=self.context.roles["validation"],
            )
        fit_wall_seconds = time.perf_counter() - started
        self.verify_fit_binding(fit)
        model = load_model(self.checkpoint(), fit["checkpoint_state_hash"])
        validation_indices = self.context.roles["validation"]
        prediction = cuda.predict(model, self.context, validation_indices)
        validation = point_metrics(
            self.context.validation_truth, prediction, self.context.preprocessing["target_scales"],
        )
        expected_metric = (self.admitted["validation"]["combined_normalized_rmse"] if anchor
                           else fit["best_validation_combined_normalized_rmse"])
        if (
            not validation["all_outputs_finite"]
            or not np.isclose(validation["combined_normalized_rmse"], expected_metric, atol=2e-7, rtol=0)
        ):
            raise RuntimeError("best checkpoint disagrees with the sealed same-device validation NRMSE")
        current = np.r_[self.labeled, self.pool]
        latent = coverage.extract_representations(model, self.context.atom, self.context.angle, current)
        if latent.shape != (len(current), 128) or not np.isfinite(latent).all():
            raise RuntimeError("latent feature order or values invalid")
        for name, values in (
            ("labeled_indices", self.labeled), ("unlabeled_indices", self.pool),
            ("validation_indices", validation_indices), ("validation_predictions", prediction),
            ("latent", latent.astype(np.float32)),
        ):
            np.save(round_root / f"{name}.npy", values, allow_pickle=False)
        timing_path = model_dir / "timing.json"
        timing = seq._json(timing_path) if timing_path.is_file() else {}
        record = {
            **self.round_identity(),
            "fit": fit,
            "validation": validation,
            "training_timing": timing,
            "fit_wall_seconds": fit_wall_seconds,
            "diagnostic_wall_seconds": time.perf_counter() - started - fit_wall_seconds,
            "reused_stage_a": anchor,
            "source_fit_receipt_sha256": (self.admitted["source_receipt_sha256"] if anchor else None),
            "files": files_under(round_root),
        }
        seq._write_json_once(receipt, record)
        self.verify_fit(record)
        return record

    def acquisition(self, fit):
        from .fixed_chemical import acquire_fixed_chemical

        directory = self.directory
        artifacts = directory / "acquisition_artifacts"
        upstream = artifacts / "contract.json"
        selected_file = artifacts / "selected_next_batch.csv"
        if upstream.is_file():
            contract = seq._json(upstream)
            verify_files(directory, contract["files"])
            selected = pd.read_csv(selected_file, dtype={"sample_id": str}).sample_id.tolist()
            if stable_hash(selected) != contract["selected_ids_ordered_hash"]:
                raise RuntimeError("cached upstream selection differs from its sealed ordered IDs")
            extra = artifacts / "auxiliary_fits.json"
            return selected, contract, seq._json(extra) if extra.is_file() else []
        if artifacts.exists():
            complete = [p.relative_to(artifacts) for p in artifacts.glob("ensemble_member_*")
                        if cuda.fit_recovery_status(p) == "complete"]
            seal_attempt(artifacts, self.root / "attempts" / directory.name, "unsealed_selection", complete)
        if self.method == "fixed_chemical32":
            artifacts.mkdir(parents=True, exist_ok=True)
            positions, audit = acquire_fixed_chemical(self.context, self.labeled, self.pool, BATCH_SIZE)
            ids = self.context.ids(self.pool[positions])
            pd.DataFrame({
                "selection_order": np.arange(BATCH_SIZE),
                "pool_position": positions,
                "canonical_index": self.pool[positions],
                "sample_id": ids,
            }).to_csv(selected_file, index=False)
            contract = {
                "definition": "model-independent fixed chemical coverage; current-L scale",
                "selected_ids_ordered_hash": stable_hash(ids),
                "source_checkpoint_consulted": False,
                "audit": audit,
                "files": {str(selected_file.relative_to(directory)): sha256_file(selected_file)},
            }
            seq._write_json_once(upstream, contract)
            return ids, contract, []
        args = SimpleNamespace(
            method=self.method, seed=self.seed, anchor_root=self.anchor_root,
            anchor_cache=None, vjp_proof=None,
        )
        return cuda.acquire(
            self.context, args, self.round, self.labeled, self.pool, self.truth,
            self.checkpoint(), fit["fit"], directory, self.base_fit,
        )

    def select(self, fit):
        directory = self.directory
        receipt = directory / "selection_receipt.json"
        source_digest = sha256_file(directory / "fit_receipt.json")
        if receipt.is_file():
            record = seq._json(receipt)
            self.verify_identity(record)
            verify_files(directory, record["files"])
        else:
            started = time.perf_counter()
            ids, contract, auxiliary = self.acquisition(fit)
            positions = b32_positions(ids, self.context.ids(self.pool))
            if stable_hash(ids) != contract["selected_ids_ordered_hash"]:
                raise RuntimeError("candidate IDs differ from the upstream acquisition seal")
            expected_members = [1, 2] if self.method == "hybrid" else []
            model = load_model(self.checkpoint(), fit["fit"]["checkpoint_state_hash"])
            predictions = cuda.predict(model, self.context, self.pool[positions])
            selected_predictions = directory / "selected_predictions.npy"
            np.save(selected_predictions, predictions, allow_pickle=False)
            files = files_under(directory, directory / "acquisition_artifacts")
            if expected_members:
                validation = self.context.roles["validation"]
                validation_outputs = [np.load(directory / "validation_predictions.npy", allow_pickle=False)]
                for fit_audit in auxiliary:
                    member_checkpoint = (directory / "acquisition_artifacts"
                                         / f"ensemble_member_{fit_audit['member']}" / "best.pt")
                    member = load_model(member_checkpoint, fit_audit["checkpoint_state_hash"])
                    validation_outputs.append(cuda.predict(member, self.context, validation))
                ensemble_path = directory / "validation_member_predictions.npy"
                np.save(ensemble_path, np.stack(validation_outputs), allow_pickle=False)
                files[ensemble_path.name] = sha256_file(ensemble_path)
            files[selected_predictions.name] = sha256_file(selected_predictions)
            record = {
                **self.round_identity(),
                "outgoing_ids": ids,
                "acquisition_contract": contract,
                "auxiliary_fits": auxiliary,
                "elapsed_seconds": time.perf_counter() - started,
                "fit_receipt_sha256": source_digest,
                "files": files,
            }
            self.verify_selection(record, source_digest)
            seq._write_json_once(receipt, record)
        self.verify_selection(record, source_digest)
        return record

    def verify_selection(self, record, source_digest):
        ids = record["outgoing_ids"]
        b32_positions(ids, self.context.ids(self.pool))
        expected_members = [1, 2] if self.method == "hybrid" else []
        auxiliary = record["auxiliary_fits"]
        if [fit["member"] for fit in auxiliary] != expected_members or any(
            fit["reused"] or fit["train_ids_hash"] != ids_hash(self.context.ids(self.labeled))
            or fit["validation_ids_hash"] != ids_hash(self.context.ids(self.context.roles["validation"]))
            or fit["test_labels_used_for_fit_or_checkpoint_selection"] != 0
            for fit in auxiliary
        ):
            raise RuntimeError("wrong auxiliary ensemble membership or training support")
        for fit_audit in auxiliary:
            member_checkpoint = (self.directory / "acquisition_artifacts"
                                 / f"ensemble_member_{fit_audit['member']}" / "best.pt")
            if sha256_file(member_checkpoint) != fit_audit["checkpoint_sha256"]:
                raise RuntimeError("auxiliary checkpoint differs from its fit audit")
        expected = self.permutation
        if expected is not None:
            start = BATCH_SIZE * self.round
            if tuple(ids) != expected[start:start + BATCH_SIZE]:
                raise RuntimeError("Random selection changed from its originally frozen permutation")
        if (
            record["fit_receipt_sha256"] != source_digest
            or record["acquisition_contract"]["selected_ids_ordered_hash"] != stable_hash(ids)
        ):
            raise RuntimeError("outgoing order or outgoing fit reference mismatches the seal")
        contract = record["acquisition_contract"]
        if self.method != "fixed_chemical32":
            binding = contract.get("input", contract)
            checkpoint_key = "evaluation_checkpoint_sha256" if self.method == "cw_lcmd" else "source_checkpoint_sha256"
            if ((binding["outer_seed"], binding["method"], binding["source_round"]) !=
                    (self.seed, self.method, self.round)
                    or binding[checkpoint_key] != sha256_file(self.checkpoint())):
                raise RuntimeError("upstream selection source differs from the current model and trajectory")
        elif contract["source_checkpoint_consulted"] is not False:
            raise RuntimeError("Fixed Chemical selection has an unexpected acquisition dependency")

    def reveal_next(self, selection):
        self.verify_identity(selection)
        if seq._json(self.directory / "selection_receipt.json") != selection:
            raise RuntimeError("cannot reveal without the persisted ordered selection seal")
        ids = selection["outgoing_ids"]
        positions = b32_positions(ids, self.context.ids(self.pool))
        next_labeled = np.r_[self.labeled, self.pool[positions]]
        retain = np.ones(len(self.pool), dtype=bool)
        retain[positions] = False
        next_pool = self.pool[retain]
        validate_trajectory_transition(
            self.context.ids(self.labeled), self.context.ids(self.pool), ids,
            self.context.ids(next_labeled), self.context.ids(next_pool),
        )
        self.revealed.extend(ids)
        self.store.freeze_acquisitions(self.revealed)
        self.truth = np.vstack((self.truth, self.store.reveal(ids, "after_acquisition_fit")))
        seq._write_json_once(self.directory / "reveal_receipt.json", {
            **self.round_identity(),
            "selection_receipt_sha256": sha256_file(self.directory / "selection_receipt.json"),
            "selected_ids_ordered_hash": stable_hash(ids),
            "label_access": self.store.audit[-1],
        })
        self.auxiliary_fits += len(selection["auxiliary_fits"])
        self.run_selection_seconds += selection["elapsed_seconds"]
        self.labeled, self.pool = next_labeled, next_pool
        self.round += 1

    def restore(self, target):
        while (self.directory / "fit_receipt.json").is_file():
            record = self.fit_current()
            if not record["reused_stage_a"]:
                self.main_fits += 1
                self.run_fit_seconds += record["training_timing"]["training_validation_checkpoint_seconds"]
            if self.round >= target or not (self.directory / "selection_receipt.json").is_file():
                return
            self.reveal_next(self.select(record))

    def step(self):
        record = self.fit_current()
        self.reveal_next(self.select(record))
        new = self.fit_current()
        self.main_fits += 1
        self.run_fit_seconds += new["training_timing"]["training_validation_checkpoint_seconds"]

    def progress(self):
        fitted = (self.directory / "fit_receipt.json").is_file()
        return {
            "round": self.round, "active_labels": len(self.labeled),
            "fit_sealed": fitted, "main_fits": self.main_fits,
            "auxiliary_fits": self.auxiliary_fits,
            "main_training_seconds": self.run_fit_seconds,
            "selection_wall_seconds": self.run_selection_seconds,
        }


def dispatch(args, packages, gpu_uuid):
    from .admission import admit_trajectory, formal_partition

    output = args.output
    methods = PRIORITY_FOUR if args.priority_four else METHODS
    end_round = FINAL_ROUNDS[args.target]
    context_root = output / "contexts"
    contexts = {seed: seq.SequentialSeedContext(
        seed, formal_partition(seed), context_root / str(seed), PREREG,
    ) for seed in SEEDS}
    states = {}
    for method in methods:
        for seed in SEEDS:
            context = contexts[seed]
            admitted = admit_trajectory(context, args.anchor_root, args.stage_a, method, gpu_uuid, packages)
            state = Trajectory(method, context, output / "rounds" / f"{method}-{seed}", args.anchor_root, admitted)
            state.restore(end_round)
            states[(method, seed)] = state
    failures = {}
    started = time.time()

    def report(status, active=None):
        progress = {state.id: state.progress() for state in states.values()}
        snapshot = {
            "status": status, "target": args.target,
            "updated_utc": now(), "worker_wall_seconds": time.time() - started,
            "active": active, "failures": failures,
            "gpu_uuid": gpu_uuid, "progress": progress,
            "trajectories": sum(entry["fit_sealed"] and entry["round"] == end_round for entry in progress.values()),
            "main_fits": sum(state.main_fits for state in states.values()),
            "auxiliary_fits": sum(state.auxiliary_fits for state in states.values()),
            "test_truth_access_count": 0,
        }
        atomic_json(output / "status.json", snapshot)
        return snapshot

    report("RUNNING")
    invocation_fits = 0
    for round_index, method, seed in phase_tasks(end_round, methods):
        state = states[(method, seed)]
        if state.round > round_index or state.id in failures:
            continue
        if state.round != round_index:
            raise RuntimeError(f"missing round {round_index} for {state.id}")
        report("RUNNING", {"trajectory": state.id, "source_round": round_index})
        try:
            state.step()
        except Exception as error:
            failures[state.id] = {"round": state.round, "type": type(error).__name__, "error": str(error)}
            report("FAILED" if "CUDA" in str(error) else "RUNNING")
            if "CUDA" in str(error) or "CUBLAS" in str(error):
                raise
            continue
        invocation_fits += 1
        print(f"V3 SEALED {state.id} L{len(state.labeled)}", flush=True)
        if args.stop_after_main_fits and invocation_fits >= args.stop_after_main_fits:
            report("PAUSED")
            return
    if failures:
        report("PARTIAL")
        raise RuntimeError(f"{len(failures)} trajectory failures remain")
    for state in states.values():
        if state.round != end_round:
            raise RuntimeError(f"trajectory missed its phase cap: {state.id}")
        state.fit_current()
    expected = expected_fits(end_round, methods)
    summary = report("COMPLETE")
    if any(summary[key] != value for key, value in expected.items()):
        raise RuntimeError("phase scientific fit accounting disagrees with the registered cohort")
    completion_name = ("phase_1_completed.json" if args.target == 813 else
                       "phase_2_priority_four_completed.json" if args.priority_four else "phase_2_completed.json")
    seq._write_json_once(output / completion_name, {
        **expected,
        "target": args.target,
        "trajectories": len(states),
        "terminal_fit_receipts_sha256": {
            state.id: sha256_file(state.directory / "fit_receipt.json") for state in states.values()
        },
        "test_truth_access_count": 0,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("anchor-root", "stage-a", "lease-root", "output"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--target", type=int, choices=FINAL_ROUNDS, default=813)
    parser.add_argument("--phase-one-review", type=Path)
    parser.add_argument("--priority-four", action="store_true")
    parser.add_argument("--stop-after-main-fits", type=int)
    args = parser.parse_args()
    if ((args.priority_four and args.target != 1005)
            or (args.stop_after_main_fits is not None and args.stop_after_main_fits < 1)):
        parser.error("invalid phase subset or invocation fit limit")
    for path in ("anchor_root", "stage_a", "lease_root", "output"):
        setattr(args, path, getattr(args, path).resolve())
    verify_release_paths(args.output, args.stage_a, args.anchor_root, args.lease_root)
    phase_review = phase_one_gate(args.output, args.phase_one_review) if args.target == 1005 else None
    stage_a = seq._json(args.stage_a / "queue_contract.json")
    verify_frozen_config(stage_a)
    chemical_qualification = verify_chemical_qualification()
    expected_uuid = stage_a["gpu_uuid"]
    if not same_uuid(cuda.physical_gpu_uuid(args.gpu), expected_uuid) or not stage_a["gpu"].startswith("NVIDIA A100"):
        raise RuntimeError("worker GPU does not match the originally qualified physical A100")
    cuda.bind_cuda_before_runtime(args.gpu)
    check_inputs()
    legacy = cuda.legacy_adapter()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            parser.exit(75, f"V3 BUSY: another V3 worker is active: {error}\n")
        if set(path.name for path in args.output.iterdir()) - {".worker.lock", "queue_contract.json"}:
            if not (args.output / "queue_contract.json").is_file():
                raise RuntimeError("existing path is not a V3 output")
        with ExitStack() as lease:
            try:
                device_uuid = lease.enter_context(cuda.physical_gpu_lease(args.lease_root, args.gpu))
            except RuntimeError as error:
                if "has an active" in str(error):
                    parser.exit(75, f"V3 BUSY: {error}\n")
                raise
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, expected_uuid)
            if packages != stage_a["packages"] or torch.cuda.get_device_name(device) != stage_a["gpu"]:
                raise RuntimeError("A100 model or scientific package environment changed after Stage A")
            seq._write_json_once(args.output / "queue_contract.json", {
                "runner_sha256": sha256_file(Path(__file__)),
                "study_source_sha256": {path.name: sha256_file(path) for path in sorted(STUDY.glob("*.py"))
                                        if path.name in {"admission.py", "fixed_chemical.py", "run_v3.py"}},
                "v2_source_sha256": {path.name: sha256_file(path) for path in sorted(cuda.STUDY.glob("*.py"))},
                "frozen_config_sha256": sha256_file(CONFIG),
                "fixed_chemical_qualification_sha256": chemical_qualification,
                "source_stage_a_queue_sha256": sha256_file(args.stage_a / "queue_contract.json"),
                "gpu_uuid": device_uuid,
                "gpu_model": stage_a["gpu"],
                "packages": packages,
                "seeds": list(SEEDS),
                "methods": list(METHODS),
                "first_target": 813,
                "last_target": 1005,
                "test_truth_access_count": 0,
            })
            if phase_review is not None:
                seq._write_json_once(args.output / "phase_2_authorization.json", {
                    "phase_1_review_sha256": phase_review,
                })
            with legacy.cuda_adapter(device):
                dispatch(args, packages, device_uuid)


if __name__ == "__main__":
    main()
