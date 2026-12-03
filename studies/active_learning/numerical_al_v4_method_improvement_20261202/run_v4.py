"""Run paired V4 phases on a qualified, exclusively leased physical GPU."""

import argparse
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import shutil
import time
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import coverage, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v2_20261127 import run_cuda as cuda
from ..numerical_al_v2_20261127.run_a100_stage_a import same_uuid
from ..numerical_al_v2_20261127.states import PREREG, check_inputs, load_model, snapshot
from ..numerical_al_v3_long_horizon_20261129 import admission, phase_integrity, run_v3 as v3
from ..numerical_al_v3_long_horizon_20261129.qualify_second_a100 import checked_fit

from .frozen import CONFIG, STUDY, assert_digest, read
from .facility import select_latent_facility
from .fusion import select_fusion
from .ivr import select_gradient_ivr
from .residuals import grouped_ridge_oof, noise_models

ARMS = {
    "A": {"common": ("fixed_ivr", "facility_fixed", "current_ivr", "core_set")},
    "B": {"gradient_ivr32": ("fixed_ivr", "facility_fixed", "current_ivr"),
          "core_set32": ("facility_fixed", "core_set")},
    "C": {"gradient_ivr32": ("residual_ivr", "current_ivr", "fusion_facility", "facility_fixed")},
    "D": {"common": ("purellm_replay",)},
}
BUDGETS = {"A": (333, 525), "B": (813, 909), "C": (813, 909), "D": (333, 365)}
FIRST_BUDGET, BATCH_SIZE = CONFIG["initial_labels"], CONFIG["batch_size"]
SOURCE_FILES = (
    "run_v4.py", "frozen.py", "facility.py", "fusion.py", "ivr.py", "residuals.py", "FROZEN_CONFIG.json",
)


@dataclass
class PairedTrajectory(v3.Trajectory):
    first_round: int
    options: dict

    def __post_init__(self):
        self.round = self.first_round
        self.labeled, self.pool = self.admitted["labeled"], self.admitted["pool"]
        self.store = self.context.new_method_store()
        self.truth = self.context.l0_truth.copy()
        self.revealed = self.context.ids(self.labeled[len(self.truth):])
        self.main_fits = self.auxiliary_fits = 0
        self.run_selection_seconds = self.run_fit_seconds = 0.0
        self.base_fit = self.admitted["fit"]
        self.permutation = None
        self.root.mkdir(parents=True, exist_ok=True)
        seq._write_json_once(self.root / "source.json", {
            **self.round_identity(),
            "source_origin": self.admitted["origin"],
            "source_receipt_sha256": self.admitted["source_receipt_sha256"],
            "checkpoint_sha256": self.base_fit["checkpoint_sha256"],
            "checkpoint_state_hash": self.base_fit["checkpoint_state_hash"],
            "target_scales": self.context.preprocessing["target_scales"],
            "training": self.context.training_config(0),
            "context_hash": stable_hash(self.context.context_contract),
            "options": self.options,
        })
        if self.revealed:
            self.store.freeze_acquisitions(self.revealed)
            self.truth = np.vstack((self.truth, self.store.reveal(self.revealed, "after_acquisition_fit")))

    def verify_fit_binding(self, fit):
        labeled, validation = self.context.ids(self.labeled), self.context.ids(self.context.roles["validation"])
        source_input = fit.get("input")
        train_hash = source_input["L_t_ids_hash"] if source_input else fit["train_ids_hash"]
        validation_ok = (source_input["training_config"] == self.context.training_config(0) if source_input
                         else fit["validation_ids_hash"] == ids_hash(validation))
        if (not validation_ok or train_hash != ids_hash(labeled)
                or any(fit[name] != self.base_fit[name] for name in ("initialization_seed", "initialization_hash"))
                or sha256_file(self.checkpoint()) != fit["checkpoint_sha256"]):
            raise RuntimeError("V4 fit differs from the fixed initialization, supported IDs or checkpoint")

    def fit_current(self):
        root = self.directory
        receipt = root / "fit_receipt.json"
        if receipt.is_file():
            record = read(receipt)
            self.verify_fit(record)
            return record
        if (root / "selection_receipt.json").exists():
            raise RuntimeError("V4 selection without sealed source fit")
        root.mkdir(parents=True, exist_ok=True)
        model_dir = root / "model"
        anchor = self.round == self.first_round
        start = time.perf_counter()
        if anchor:
            model_dir.mkdir(exist_ok=True)
            if not self.checkpoint().is_file():
                temporary = model_dir / f".anchor-{uuid4().hex}.tmp"
                shutil.copyfile(self.admitted["checkpoint"], temporary)
                temporary.replace(self.checkpoint())
            fit = self.base_fit
        else:
            if cuda.fit_recovery_status(model_dir) == "partial":
                v3.seal_attempt(model_dir, self.root / "attempts" / root.name, "partial_V4_main_fit")
            fit = self.context.fit(
                method=self.method, round_index=self.round, labeled_indices=self.labeled,
                labeled_truth=self.truth, runtime=model_dir, prediction_indices=self.context.roles["validation"],
            )
        fitting = time.perf_counter() - start
        self.verify_fit_binding(fit)
        model = load_model(self.checkpoint(), fit["checkpoint_state_hash"])
        valid = self.context.roles["validation"]
        prediction = cuda.predict(model, self.context, valid)
        metrics = point_metrics(self.context.validation_truth, prediction, self.context.preprocessing["target_scales"])
        if (not metrics["all_outputs_finite"] or not anchor and not np.isclose(
                metrics["combined_normalized_rmse"], fit["best_validation_combined_normalized_rmse"], atol=2e-7, rtol=0)):
            raise RuntimeError("V4 refit validation disagrees with its same-device history")
        latent = coverage.extract_representations(model, self.context.atom, self.context.angle, np.r_[self.labeled, self.pool])
        if latent.shape != (len(self.labeled) + len(self.pool), 128):
            raise RuntimeError("invalid V4 ordered latent dimensions")
        for name, values in (("labeled_indices", self.labeled), ("unlabeled_indices", self.pool),
                             ("validation_indices", valid), ("validation_predictions", prediction), ("latent", latent)):
            np.save(root / f"{name}.npy", values, allow_pickle=False)
        timing = model_dir / "timing.json"
        record = {
            **self.round_identity(), "fit": fit, "validation": metrics,
            "fit_wall_seconds": fitting, "diagnostic_wall_seconds": time.perf_counter() - start - fitting,
            "training_timing": read(timing) if timing.is_file() else {},
            "reused_stage_a": anchor, "source_fit_receipt_sha256": self.admitted["source_receipt_sha256"] if anchor else None,
            "files": v3.files_under(root),
        }
        seq._write_json_once(receipt, record)
        return record

    def acquisition(self, fit):
        started = time.perf_counter()
        root = self.directory
        artifacts = root / "acquisition_artifacts"
        choice_path = artifacts / "selected_next_batch.csv"
        seal = artifacts / "contract.json"
        if seal.is_file():
            contract = read(seal)
            v3.verify_files(root, contract["files"])
            return pd.read_csv(choice_path, dtype={"sample_id": str}).sample_id.tolist(), contract, []
        if artifacts.exists():
            v3.seal_attempt(artifacts, self.root / "attempts" / root.name, "partial_V4_acquisition")
        artifacts.mkdir()
        latent = phase_integrity.checked_array(root, fit, "latent")
        u0 = self.context.roles["u0"]
        reference = self.pool
        audit, scores, trace = {}, None, None
        if self.method in ("fixed_ivr", "current_ivr", "residual_ivr"):
            gradient_started = time.perf_counter()
            scale = np.asarray([self.context.preprocessing["target_scales"][name] for name in ("V1", "V2")])
            model = load_model(self.checkpoint(), fit["fit"]["checkpoint_state_hash"])
            g = cuda.CONFIG["acquisition"]["gradient"]
            key = (g["sketch_dimension"], self.seed + g["projection_seed_offset"])
            raw, reused, backend = cuda.current_gradient_bank(
                model, self.context, np.r_[self.labeled, self.pool], key, fit["fit"]["checkpoint_sha256"],
                cache_root=self.root.parents[2] / "gradient_cache",
            )
            bank = raw / scale[None, :, None]
            np.save(artifacts / "gradient_bank.npy", bank, allow_pickle=False)
            noise = None
            if self.method == "residual_ivr":
                groups = self.context.data.iloc[self.labeled].canonical_smiles.to_numpy()
                proxy = grouped_ridge_oof(latent[:len(self.labeled)], self.truth / scale, groups, seed=self.seed)
                noise_pool, noise_audit = noise_models(proxy["normalized_residuals"], molecule_groups=groups)
                noise = noise_pool[self.options["noise_model"]]
                audit["residual_proxy"] = {**proxy["audit"], **noise_audit, "noise_matrix": noise.tolist()}
            audit.update(gradient_cache_reused=reused, gradient_backend=backend,
                         gradient_bank_seconds=time.perf_counter() - gradient_started)
            if self.method == "fixed_ivr":
                reference = u0
            choice = select_gradient_ivr(
                bank, self.labeled, self.pool, fixed_reference=u0 if self.method == "fixed_ivr" else None,
                observation_noise=noise, batch_size=BATCH_SIZE,
            )
            positions, scores, trace = (choice[key] for key in ("selected_candidate_positions", "initial_scores", "trace"))
            audit.update(choice["audit"])
        elif self.method == "core_set":
            positions = coverage.coreset_tp_select(latent[len(self.labeled):], latent[:len(self.labeled)], BATCH_SIZE)
        elif self.method == "purellm_replay":
            positions = v3.b32_positions(self.options["outgoing_ids"], self.context.ids(self.pool))
            audit["archived_B32_source_sha256"] = self.options["source_sha256"]
        else:
            reference = self.pool if self.method == "facility_u" else u0
            if self.method == "fusion_facility":
                choice = select_fusion(self.context.data, latent, self.labeled, self.pool, BATCH_SIZE,
                                       alpha=CONFIG["fusion"]["formal_alpha"], selector="facility",
                                       reference_indices=reference)
            elif self.method in ("facility_u", "facility_fixed"):
                choice = select_latent_facility(latent, self.labeled, self.pool, BATCH_SIZE, reference_indices=reference)
            else:
                raise RuntimeError(f"unsupported V4 method {self.method}")
            positions, scores, trace = choice.selected_pool_positions, choice.initial_scores, choice.trace
            audit.update(choice.audit)
        positions = np.asarray(positions)
        ids = self.context.ids(self.pool[positions])
        if not np.array_equal(v3.b32_positions(ids, self.context.ids(self.pool)), positions):
            raise RuntimeError("V4 batch did not map back to the original pool positions")
        if scores is not None:
            pd.DataFrame({"sample_id": self.context.ids(self.pool), "singleton_score": scores}).to_csv(
                artifacts / "singleton_scores.csv", index=False)
        if trace is not None:
            atomic_json(artifacts / "score_trace.json", trace)
        pd.DataFrame({"selection_order": range(BATCH_SIZE), "pool_position": positions,
                      "canonical_index": self.pool[positions], "sample_id": ids}).to_csv(choice_path, index=False)
        contract = {
            "method": self.method, "outer_seed": self.seed, "source_round": self.round,
            "source_checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
            "source_checkpoint_state_hash": fit["fit"]["checkpoint_state_hash"],
            "ordered_labeled_ids_hash": self.round_identity()["labeled_ids_hash"],
            "ordered_pool_ids_hash": self.round_identity()["pool_ids_hash"],
            "selected_ids_ordered_hash": stable_hash(ids),
            "ordered_reference_ids_hash": stable_hash(self.context.ids(reference)),
            "audit": audit, "elapsed_seconds": time.perf_counter() - started,
            "files": v3.files_under(root, artifacts),
        }
        seq._write_json_once(seal, contract)
        return ids, contract, []


def admit_origin(args, context, origin, first_round, stage):
    if origin == "common":
        labeled, pool, checkpoint, fit = snapshot(context, args.anchor_root, 0)
        return {"labeled": labeled, "pool": pool, "checkpoint": checkpoint, "fit": fit, "origin": origin,
                "source_receipt_sha256": sha256_file(checkpoint.parent.parent / "contract.json")}
    admitted = admission.admit_trajectory(context, args.anchor_root, args.stage_a, origin, stage["gpu_uuid"], stage["packages"])
    route = args.v3 / "rounds" / f"{origin}-{context.seed}"
    _, phase = phase_integrity.phase_completion(args.v3, 813, v3.METHODS)
    source = read(route / "source.json")
    labeled, pool = admitted["labeled"], admitted["pool"]
    if (source["source_receipt_sha256"] != admitted["source_receipt_sha256"]
            or source["context_hash"] != stable_hash(context.context_contract)
            or source["target_scales"] != context.preprocessing["target_scales"]
            or source["training"] != context.training_config()):
        raise RuntimeError("historical method origin differs from the Stage A admission")
    for index in range(v3.starting_round(origin), first_round + 1):
        directory = route / f"round_{index:02d}"
        identity = {"method": origin, "seed": context.seed, "round": index,
                    "active_labels": FIRST_BUDGET + index * BATCH_SIZE, "test_truth_access_count": 0}
        path, record = checked_fit(directory, identity, context, labeled, pool, admitted["fit"])
        if index < first_round:
            labeled, pool, _ = phase_integrity.verify_transition(
                directory, source, identity, path, labeled, pool,
                context.data.sample_id.astype(str).to_numpy(), context.roles["validation"],
            )
    assert_digest(path, phase["terminal_fit_receipts_sha256"][f"{origin}-{context.seed}"])
    fit = record["fit"]
    historically_selected = context.ids(labeled[len(context.l0_truth):])
    store = context.new_method_store()
    store.freeze_acquisitions(historically_selected)
    truth = np.vstack((context.l0_truth, store.reveal(historically_selected, "after_acquisition_fit")))
    admission._verify_fit(directory, context, source["context_hash"], labeled, truth, record)
    return {"labeled": labeled, "pool": pool, "checkpoint": directory / "model/best.pt",
            "fit": fit, "origin": origin, "source_receipt_sha256": sha256_file(path)}


def run_phase(args, gpu_uuid, packages):
    first, last = ((budget - FIRST_BUDGET) // BATCH_SIZE for budget in BUDGETS[args.phase])
    stage = read(args.stage_a / "queue_contract.json")
    v3.verify_frozen_config(stage)
    phase_root = args.output / f"phase_{args.phase}"
    phase_root.mkdir(parents=True, exist_ok=True)
    expected = (last - first) * len(CONFIG["seeds"]) * sum(map(len, ARMS[args.phase].values()))
    options = read(args.phase_options) if args.phase_options else {}
    if args.phase == "C" and (options.get("noise_model") not in ("R1", "R2", "R3")
                              or options.get("decision") != "APPROVE_PHASE_C"
                              or options.get("frozen_config_sha256") != sha256_file(STUDY / "FROZEN_CONFIG.json")):
        raise RuntimeError("Phase C requires a bound review of the advance criteria and frozen residual estimator")
    if args.phase == "D" and set(options.get("first_batches", {})) != set(map(str, CONFIG["seeds"])):
        raise RuntimeError("Phase D requires all five archived ordered PureLLM B32 batches")
    seq._write_json_once(phase_root / "contract.json", {
        "phase": args.phase, "start_budget": BUDGETS[args.phase][0], "terminal_budget": BUDGETS[args.phase][1],
        "physical_gpu_uuid": gpu_uuid, "packages": packages, "paired_protocol": "V4 same physical GPU",
        "seeds": CONFIG["seeds"], "arms": {origin: list(methods) for origin, methods in ARMS[args.phase].items()}, "expected_main_fits": expected,
        "hardware_sha256": sha256_file(args.hardware), "options": options,
        "phase_zero_sha256": {str(seed): sha256_file(args.frozen / f"seed_{seed}.json") for seed in CONFIG["seeds"]},
        "software_sha256": {name: sha256_file(STUDY / name) for name in SOURCE_FILES},
        "archive_stage_a_sha256": sha256_file(args.stage_a / "queue_contract.json"),
        "archive_v3_sha256": sha256_file(args.v3 / "phase_1_completed.json"), "test_truth_access_count": 0,
    })
    states, failures = {}, {}

    def status(state, active=None):
        report = {"status": state, "phase": args.phase, "pid": os.getpid(),
                  "gpu_uuid": gpu_uuid, "utc": v3.now(), "active": active, "failures": failures,
                  "expected_main_fits": expected, "progress": {key: item.progress() for key, item in states.items()}}
        atomic_json(phase_root / "status.json", report)

    for seed in CONFIG["seeds"]:
        context = seq.SequentialSeedContext(seed, admission.formal_partition(seed), args.output / "contexts" / str(seed), PREREG)
        for origin, methods in ARMS[args.phase].items():
            admitted = admit_origin(args, context, origin, first, stage)
            for method in methods:
                key = f"{origin}-{method}-{seed}"
                arm_options = {}
                if method == "residual_ivr":
                    arm_options["noise_model"] = options["noise_model"]
                if method == "purellm_replay":
                    arm_options = {"outgoing_ids": options["first_batches"][str(seed)],
                                   "source_sha256": sha256_file(args.phase_options)}
                state = PairedTrajectory(method, context, phase_root / "rounds" / key, args.anchor_root,
                                         admitted, first, arm_options)
                state.restore(last)
                states[key] = state
    for round_index in range(first, last):
        for key, state in states.items():
            if state.round > round_index:
                continue
            status("RUNNING", {"trajectory": key, "budget": len(state.labeled)})
            try:
                state.step()
            except Exception as error:
                failures[key] = {"round": state.round, "error": str(error), "type": type(error).__name__}
                status("FAILED", {"trajectory": key, "budget": len(state.labeled)})
                raise
            print(f"V4 {args.phase} {key} sealed L{len(state.labeled)}", flush=True)
    if sum(state.main_fits for state in states.values()) != expected or any(s.round != last for s in states.values()):
        raise RuntimeError("paired phase has incomplete or extra fits")
    seq._write_json_once(phase_root / "complete.json", {
        "contract_sha256": sha256_file(phase_root / "contract.json"), "completed_main_fits": expected,
        "terminal_fit_receipts": {key: sha256_file(s.directory / "fit_receipt.json") for key, s in states.items()},
        "test_truth_access_count": 0,
    })
    status("COMPLETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("output", "v3", "stage-a", "anchor-root", "lease-root", "hardware", "frozen"):
        parser.add_argument(f"--{option}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--phase-options", type=Path)
    parser.add_argument("--phase", choices=ARMS, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    hardware = read(args.hardware)
    gpu_uuid = cuda.physical_gpu_uuid(args.gpu)
    if (hardware["status"] != "PASS" or hardware["passed_seeds"] != CONFIG["seeds"]
            or not same_uuid(gpu_uuid, hardware["gpu_uuid"]) or hardware["test_truth_access_count"]
            or hardware["frozen_config_sha256"] != sha256_file(STUDY / "FROZEN_CONFIG.json")
            or args.lease_root.name != gpu_uuid):
        raise RuntimeError("V4 hardware, software or physical lease qualification is missing")
    for seed in CONFIG["seeds"]:
        receipt = read(args.frozen / f"seed_{seed}.json")
        if (receipt["seed"] != seed or receipt["frozen_config_sha256"] != sha256_file(STUDY / "FROZEN_CONFIG.json")
                or receipt["test_truth_access_count"] or receipt["new_qgeognn_fits"] or receipt["new_label_reveals"]
                or {(r["source_method"], r["budget"]) for r in receipt["states"] if r["baseline_exact"]}
                != {(method, budget) for method in ("gradient_ivr32", "core_set32") for budget in CONFIG["frozen_budgets"]}):
            raise RuntimeError(f"incomplete frozen exact replay, seed {seed}")
    v3.verify_release_paths(args.output, args.stage_a, args.anchor_root, args.lease_root)
    if args.output.is_relative_to(args.v3) or args.v3.is_relative_to(args.output):
        raise RuntimeError("V4 output overlaps V3")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cuda.bind_cuda_before_runtime(args.gpu)
    check_inputs()
    legacy = cuda.legacy_adapter()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".worker.lock").open("a") as worker_lock:
        fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with cuda.physical_gpu_lease(args.lease_root, args.gpu):
            _, packages = legacy.frozen_inputs()
            if packages != hardware["packages"]:
                raise RuntimeError("V4 package contract differs from the physical GPU qualification")
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, gpu_uuid)
            if list(torch.cuda.get_device_capability(device)) != CONFIG["hardware"]["required_capability"]:
                raise RuntimeError("unexpected capability for the qualified A100")
            with legacy.cuda_adapter(device):
                run_phase(args, gpu_uuid, packages)


if __name__ == "__main__":
    main()
