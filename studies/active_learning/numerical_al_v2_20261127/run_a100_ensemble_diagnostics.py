"""Capture nested A100 committees on the registered historical Random states."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import math
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import coverage, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.benchmark_protocol import initialization_seed
from src.qgeognn_al.active_learning_v2.cache import array_hash
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .run_cuda import (
    bind_cuda_before_runtime, fit_recovery_status, legacy_adapter, physical_gpu_lease,
    predict, verified_cuda_uuid, verify_outgoing,
)
from .states import CONFIG, LEGACY_INPUT, PREREG, STUDY, check_inputs, load_model, snapshot

PLAN_PATH = STUDY / "A100_ENSEMBLE_DIAGNOSTIC_PLAN.json"
PLAN_SHA256 = "ed8b7eb5ec75fa80f5f165c40a574dbb1e66d13b633d6890ca167f7983d7c2ad"
FIT_ORIGIN = "diagnostic_a100_fit"
ANCHOR_ORIGIN = "historical_random_cuda_anchor"
B_ORIGIN = "a100_stage_b_hybrid_reuse"
OUTPUT_COLUMNS = ["V1_q10", "V1_q50", "V1_q90", "V2_q10", "V2_q50", "V2_q90"]


def same_uuid(left, right):
    return left.lower().removeprefix("gpu-") == right.lower().removeprefix("gpu-")


def check_plan():
    if sha256_file(PLAN_PATH) != PLAN_SHA256:
        raise RuntimeError("ensemble diagnostic plan changed")
    plan = seq._json(PLAN_PATH)
    states = plan["states"]
    if (plan["seeds"] != CONFIG["stage_a"]["seeds"]
            or [row["round"] for row in states] != CONFIG["frozen_states"]["random_rounds"]
            or plan["source_arm"] != "random"
            or any(row["labels"] != 333 + 32 * row["round"] for row in states)
            or states[0]["evaluate_prefixes"] != CONFIG["frozen_states"]["ensemble_ks"]):
        raise RuntimeError("ensemble diagnostics must use the original frozen seed and state roster")
    fresh = len(plan["seeds"]) * sum(row["members"] - 1 for row in states if row["mode"] == "fit")
    reuse = len(plan["seeds"]) * sum(row["members"] - 1 for row in states if row["mode"] == "reuse-stage-b")
    if fresh != plan["fresh_auxiliary_fits"] or reuse != plan["reused_stage_b_auxiliary_fits"]:
        raise RuntimeError("ensemble diagnostic fit budget changed")
    return plan


def verify_stage_a(path, plan):
    digest = sha256_file(path)
    if digest != plan["stage_a_queue_contract_sha256"]:
        raise RuntimeError("A100 device qualification contract differs from the completed Stage A block")
    record = seq._json(path)
    if (record["gpu"] != plan["gpu_model"] or not same_uuid(record["gpu_uuid"], plan["gpu_uuid"])
            or record["frozen_config_sha256"] != sha256_file(STUDY / "FROZEN_CONFIG.json")
            or record["test_truth_access_count"] != 0):
        raise RuntimeError("A100 Stage A contract disagrees with diagnostic hardware or label policy")
    return record["packages"], digest


def verify_stage_b_queue(root, plan, hardware):
    path = root / "queue_contract.json"
    queue = seq._json(path)
    if (queue["a100_stage_a_decision_sha256"] != plan["stage_a_decision_sha256"]
            or queue["stage_b_rules_sha256"] != plan["stage_b_rules_sha256"]
            or queue["frozen_config_sha256"] != hardware["frozen_config_sha256"]
            or queue["packages"] != hardware["packages"] or queue["gpu"] != hardware["gpu_name"]
            or not same_uuid(queue["gpu_uuid"], hardware["gpu_uuid"])
            or queue["seeds"] != plan["seeds"] or queue["methods"] != ["hybrid", "cw_lcmd", "gradient_ivr32"]
            or queue["budgets"] != CONFIG["stage_b"]["budgets"] or queue["test_truth_access_count"] != 0):
        raise RuntimeError("Stage B queue is not the sealed same-A100 branch used by this diagnostic")
    return queue, sha256_file(path)


def protected_file(directory, files, relative):
    path = directory / relative
    if sha256_file(path) != files[relative]:
        raise RuntimeError(f"protected source file differs: {path}")
    return path


def verify_member_fit(fit, checkpoint, context, labeled, member, prediction_rows):
    validation_ids = context.ids(context.roles["validation"])
    if (fit["train_ids_hash"] != ids_hash(context.ids(labeled))
            or fit["validation_ids_hash"] != ids_hash(validation_ids)
            or fit["train_rows"] != len(labeled) or fit["validation_rows"] != len(validation_ids)
            or fit["prediction_rows"] != prediction_rows
            or fit["initialization_seed"] != initialization_seed(context.seed, member)
            or fit["test_labels_used_for_fit_or_checkpoint_selection"] != 0
            or fit["test_graph_label_state"] != "zero_sentinel"
            or fit["model_variant"] != "qgeognn_v2" or fit["parameter_count"] != 458952
            or sha256_file(checkpoint) != fit["checkpoint_sha256"]
            or not math.isfinite(fit["training_seconds"]) or fit["training_seconds"] <= 0):
        raise RuntimeError(f"unsafe or incompatible fit audit: {checkpoint}")
    record = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if record["training_config"] != context.training_config(member) or (
        record["preprocessing"]["target_scales"] != context.preprocessing["target_scales"]
    ):
        raise RuntimeError(f"checkpoint training configuration differs from frozen state: {checkpoint}")


def verify_anchor_member(checkpoint, anchor, context, labeled):
    audit = protected_file(checkpoint.parent.parent, anchor["files"], "model/fit_audit.json")
    fit = seq._json(audit)
    if (fit["fit_contract_hash"] != anchor["evaluation_fit_contract_hash"]
            or fit["initialization_hash"] != anchor["initialization_hash"]
            or fit["checkpoint_state_hash"] != anchor["checkpoint_state_hash"]):
        raise RuntimeError("historical main model audit differs from its round receipt")
    # The archived model wrote test-X predictions. Their file is outside this diagnostic.
    verify_member_fit(fit, checkpoint, context, labeled, 0, len(context.roles["test"]))
    return checkpoint, audit, fit


def verify_stage_b_members(root, queue, context, labeled, pool, anchor):
    run = root / "windows" / f"hybrid-{context.seed}"
    contract_path = run / "run_contract.json"
    receipt_path = run / "round_15/round_receipt.json"
    contract, receipt = seq._json(contract_path), seq._json(receipt_path)
    source_input = anchor["input"]
    if (
        contract["seed"] != context.seed or contract["method"] != "hybrid" or contract["stage"] != "B"
        or contract["source_checkpoint_sha256"] != anchor["checkpoint_sha256"]
        or contract["source_round_hash"] != stable_hash(anchor)
        or contract["source_checkpoint_sha256"] != queue["anchor_checkpoint_sha256"][str(context.seed)]
        or contract["gpu"] != queue["gpu"] or not same_uuid(contract["gpu_uuid"], queue["gpu_uuid"])
        or contract["cuda_environment"] != queue["packages"]
        or contract["protocol_sha256"] != queue["frozen_config_sha256"]
        or contract["budgets"] != queue["budgets"] or contract["training"] != source_input["training_config"]
        or contract["vjp_proof_sha256"] is not None or contract["test_label_access_count"] != 0
        or receipt["seed"] != context.seed or receipt["method"] != "hybrid" or receipt["stage"] != "B"
        or receipt["active_labels"] != 813 or receipt["fit"] != anchor or receipt["test_truth_access_count"] != 0
        or receipt["labeled_ids_hash"] != source_input["L_t_ids_hash"]
        or receipt["pool_ids_hash"] != source_input["U_t_ids_hash"]
    ):
        raise RuntimeError(f"Stage B Hybrid round did not start from the exact Random L813 state: {run}")
    directory = receipt_path.parent
    verify_outgoing(directory, receipt)
    acquisition_path = protected_file(directory, receipt["files"], "acquisition_artifacts/contract.json")
    acquisition = seq._json(acquisition_path)
    if (acquisition["source_round"] != 15 or acquisition["source_checkpoint_sha256"] != anchor["checkpoint_sha256"]
            or acquisition["source_checkpoint_state_hash"] != anchor["checkpoint_state_hash"]
            or acquisition["ordered_labeled_ids_hash"] != source_input["ordered_L_t_hash"]
            or acquisition["ordered_pool_ids_hash"] != source_input["ordered_U_t_hash"]):
        raise RuntimeError("Stage B Hybrid acquisition inputs changed")
    if len(receipt["auxiliary_fits"]) != 2:
        raise RuntimeError("Stage B Hybrid round must provide exactly two auxiliary models")
    result = {}
    for member, enrolled in enumerate(receipt["auxiliary_fits"], 1):
        stem = f"acquisition_artifacts/ensemble_member_{member}"
        checkpoint = protected_file(directory, receipt["files"], f"{stem}/best.pt")
        audit = protected_file(directory, receipt["files"], f"{stem}/fit_audit.json")
        predictions = protected_file(directory, receipt["files"], f"{stem}/predictions.csv.gz")
        fit = seq._json(audit)
        if (enrolled["reused"] or enrolled["member"] != member or enrolled["outer_seed"] != context.seed
                or enrolled["round"] != 15 or enrolled["method"] != "hybrid"
                or any(enrolled[key] != value for key, value in fit.items())
                or sha256_file(predictions) != fit["prediction_sha256"]):
            raise RuntimeError(f"Stage B member fit does not match its sealed round: {checkpoint}")
        issued_ids = pd.read_csv(predictions, usecols=["sample_id"], dtype={"sample_id": str})
        if issued_ids.sample_id.tolist() != context.ids(pool):
            raise RuntimeError("Stage B member prediction file is not ordered current U")
        verify_member_fit(fit, checkpoint, context, labeled, member, len(pool))
        result[member] = checkpoint, audit, fit
    provenance = {
        "stage_b_run_contract_sha256": sha256_file(contract_path),
        "stage_b_round_receipt_sha256": sha256_file(receipt_path),
        "stage_b_acquisition_contract_sha256": sha256_file(acquisition_path),
    }
    return result, provenance


def train_member(context, labeled, truth, positions, member, round_index, output):
    runtime = output / "fit"
    if fit_recovery_status(runtime) == "partial":
        raise RuntimeError(f"partial member fit requires reconciliation before retry: {runtime}")
    enrolled = context.fit(
        method="a100_frozen_ensemble_diagnostic", round_index=round_index, labeled_indices=labeled,
        labeled_truth=truth, runtime=runtime, member=member, prediction_indices=positions,
    )
    checkpoint, audit = runtime / "best.pt", runtime / "fit_audit.json"
    fit = seq._json(audit)
    if any(enrolled[key] != value for key, value in fit.items()):
        raise RuntimeError("saved new fit audit disagrees with accepted result")
    verify_member_fit(fit, checkpoint, context, labeled, member, len(positions))
    return checkpoint, audit, fit


def diagnostic_truth(context, labeled):
    store = context.new_method_store()
    previous = context.ids(labeled[len(context.l0_truth):])
    if previous:
        store.freeze_acquisitions(previous)
        known = store.reveal(previous, "after_acquisition_fit")
        truth = np.vstack((context.l0_truth, known))
    else:
        truth = context.l0_truth
    if any("test" in item["roles"].split("+") for item in store.audit):
        raise RuntimeError("diagnostic label loader accessed a test role")
    return truth, store.audit


def atomic_array(path, values, *, compressed=False):
    temporary = path.with_name(f".{path.stem}_{uuid4().hex}{path.suffix}")
    if compressed:
        np.savez_compressed(temporary, **values)
    else:
        np.save(temporary, values, allow_pickle=False)
    temporary.replace(path)


def read_saved_member(output, identity, positions, source=None):
    receipt = seq._json(output / "member_receipt.json")
    file = output / "predictions.npy"
    digests = receipt["files"]
    if (any(receipt[key] != value for key, value in identity.items())
            or receipt["test_truth_access_count"] != 0
            or sha256_file(file) != digests["predictions.npy"]):
        raise RuntimeError(f"sealed member receipt changes its scope or prediction digest: {output}")
    if identity["origin"] == FIT_ORIGIN:
        seq._assert_protected(output, {key: value for key, value in digests.items() if key.startswith("fit/")})
        checkpoint, audit = output / "fit/best.pt", output / "fit/fit_audit.json"
        original_fit = seq._json(audit)
    else:
        checkpoint, audit, original_fit = source
    if (receipt["checkpoint_sha256"] != sha256_file(checkpoint)
            or receipt["fit_audit_sha256"] != sha256_file(audit)
            or any(receipt[key] != original_fit[key] for key in (
                "checkpoint_state_hash", "fit_contract_hash", "initialization_seed", "initialization_hash",
                "train_ids_hash", "validation_ids_hash", "training_seconds",
            ))):
        raise RuntimeError(f"sealed member fit source changed: {output}")
    values = np.load(file, allow_pickle=False)
    if (values.shape != (len(positions), 6) or values.dtype != np.float32 or not np.isfinite(values).all()
            or array_hash(values) != receipt["prediction_sha256"]):
        raise RuntimeError(f"sealed predictions changed: {file}")
    return values, receipt


def capture_member(context, state, positions, labeled, labels, member, origin, output, source=None):
    identity = {
        "member": member, "origin": origin, "reused": origin != FIT_ORIGIN,
        "seed": context.seed, "source_round": state["round"],
        "training_seed": context.training_config(member)["seed"],
        "train_ids_hash": ids_hash(context.ids(labeled)),
        "validation_ids_hash": ids_hash(context.ids(context.roles["validation"])),
        "ordered_prediction_ids_hash": stable_hash(context.ids(positions)),
        "prediction_role": "current_U_t_then_validation",
    }
    path = output / "member_receipt.json"
    if path.exists():
        return read_saved_member(output, identity, positions, source)
    output.mkdir(parents=True, exist_ok=True)
    if origin == FIT_ORIGIN:
        source = train_member(context, labeled, labels, positions, member, state["round"], output)
    checkpoint, audit, fit = source
    started = time.perf_counter()
    if origin == FIT_ORIGIN:
        raw = pd.read_csv(audit.parent / "predictions.csv.gz", dtype={"sample_id": str})
        if raw.sample_id.tolist() != context.ids(positions):
            raise RuntimeError("new diagnostic member predictions changed their explicit U/validation order")
        values = raw[OUTPUT_COLUMNS].to_numpy(np.float32)
        inference_seconds = 0.0  # The existing trainer includes this inference in fit wall time.
    else:
        model = load_model(checkpoint, fit["checkpoint_state_hash"])
        values = np.asarray(predict(model, context, positions), dtype=np.float32)
        inference_seconds = time.perf_counter() - started
    if values.shape != (len(positions), 6) or not np.isfinite(values).all():
        raise RuntimeError("diagnostic member has invalid six-output predictions")
    file = output / "predictions.npy"
    atomic_array(file, values)
    files = {"predictions.npy": sha256_file(file)}
    if origin == FIT_ORIGIN:
        fit_paths = ["best.pt", "fit_audit.json", "predictions.csv.gz", "history.csv", "timing.json"]
        files.update({f"fit/{name}": sha256_file(audit.parent / name) for name in fit_paths})
        if files["fit/predictions.csv.gz"] != fit["prediction_sha256"]:
            raise RuntimeError("fit's frozen prediction CSV digest changed")
    receipt = {
        **identity,
        **{key: fit[key] for key in (
            "initialization_seed", "initialization_hash", "checkpoint_sha256", "checkpoint_state_hash",
            "fit_contract_hash", "training_seconds", "best_epoch", "epochs_run",
        )},
        "fit_audit_sha256": sha256_file(audit), "prediction_sha256": array_hash(values),
        "charged_training_seconds": float(fit["training_seconds"]) if origin == FIT_ORIGIN else 0.0,
        "inference_seconds": inference_seconds, "test_truth_access_count": 0, "files": files,
    }
    seq._write_json_once(path, receipt)
    print(f"SEALED ensemble diagnostic seed={context.seed} round={state['round']} member={member} {origin}",
          flush=True)
    return values, receipt


def capture_state(args, context, state, hardware, b_queue=None):
    source_round = state["round"]
    labeled, pool, checkpoint, anchor = snapshot(context, args.anchor_root, source_round)
    validation = context.roles["validation"]
    if len(labeled) != state["labels"] or np.intersect1d(np.r_[pool, validation], context.roles["test"]).size:
        raise RuntimeError("state differs from the diagnostic roster or contains a test row")
    positions = np.r_[pool, validation]
    source_input = anchor["input"]
    seed = context.seed
    split = seq.STUDY / "splits" / f"row_seed_{seed}.csv"
    split_hash = sha256_file(split)
    if LEGACY_INPUT["sha256"][str(split.relative_to(seq.STUDY.parents[2]))] != split_hash:
        raise RuntimeError("seed split differs from formal CUDA source receipt")
    output = args.output / f"seed_{seed}_round_{source_round:02d}"
    output.mkdir(exist_ok=True)
    receipt_path = output / "receipt.json"
    arrays_path = output / "arrays.npz"
    source_members = {0: verify_anchor_member(checkpoint, anchor, context, labeled)}
    source_extra = {}
    if b_queue is None:
        labels, label_audit = diagnostic_truth(context, labeled)
    else:
        queue, queue_hash = b_queue
        others, provenance = verify_stage_b_members(args.stage_b, queue, context, labeled, pool, anchor)
        source_members.update(others)
        source_extra = {"stage_b_queue_contract_sha256": queue_hash, **provenance}
        labels, label_audit = None, []  # The B path only exports inference from sealed member checkpoints.
    expected = {
        **hardware, **source_extra, "seed": seed, "source_round": source_round,
        "labels": len(labeled), "pool_rows": len(pool), "validation_rows": len(validation),
        "source_receipt_hash": stable_hash(anchor), "source_checkpoint_sha256": anchor["checkpoint_sha256"],
        "source_checkpoint_state_hash": anchor["checkpoint_state_hash"],
        "L_t_ids_hash": source_input["L_t_ids_hash"], "U_t_ids_hash": source_input["U_t_ids_hash"],
        "ordered_L_t_hash": source_input["ordered_L_t_hash"], "ordered_U_t_hash": source_input["ordered_U_t_hash"],
        "validation_ids_hash": ids_hash(context.ids(validation)),
        "ordered_validation_ids_hash": stable_hash(context.ids(validation)), "split_file_sha256": split_hash,
        "source_data_sha256": context.context_contract["source_sha256"],
        "graph_cache_sha256": context.context_contract["source_graph_cache_sha256"],
        "sequential_code_hash": source_input["code_hash"], "normalization": asdict(context.normalization),
        "endpoint_scales": context.preprocessing["target_scales"],
        "evaluate_prefixes": state["evaluate_prefixes"], "ensemble_size": state["members"],
        "prediction_columns": OUTPUT_COLUMNS, "prediction_units": "mL",
        "prediction_role": "current_U_t_then_validation", "test_truth_access_count": 0,
    }
    values, members = [], []
    for member in range(state["members"]):
        origin = ANCHOR_ORIGIN if member == 0 else B_ORIGIN if b_queue is not None else FIT_ORIGIN
        member_root = output / f"member_{member:02d}"
        member_values, member_receipt = capture_member(
            context, state, positions, labeled, labels, member, origin, member_root, source_members.get(member),
        )
        values.append(member_values)
        members.append(member_receipt)
    if receipt_path.exists():
        saved = seq._json(receipt_path)
        if (any(saved[key] != value for key, value in expected.items()) or saved["members"] != members
                or sha256_file(arrays_path) != saved["arrays_sha256"]):
            raise RuntimeError("sealed ensemble pack changed")
        return saved
    model = load_model(checkpoint, anchor["checkpoint_state_hash"])
    started = time.perf_counter()
    latent = coverage.extract_representations(model, context.atom, context.angle, np.r_[labeled, pool])
    val_latent = coverage.extract_representations(model, context.atom, context.angle, validation)
    latent_seconds = time.perf_counter() - started
    arrays = {
        "labeled": labeled, "pool": pool, "validation": validation,
        "labeled_ids": np.asarray(context.ids(labeled), dtype=str),
        "pool_ids": np.asarray(context.ids(pool), dtype=str),
        "validation_ids": np.asarray(context.ids(validation), dtype=str),
        "l0_truth": context.l0_truth, "validation_truth": context.validation_truth,
        "predictions": np.stack(values), "latent": latent, "validation_latent": val_latent,
    }
    atomic_array(arrays_path, arrays, compressed=True)
    receipt = {
        **expected, "arrays_sha256": sha256_file(arrays_path), "members": members,
        "member_checkpoint_sha256": [member["checkpoint_sha256"] for member in members],
        "member_receipt_sha256": [
            sha256_file(output / f"member_{member:02d}/member_receipt.json") for member in range(len(members))
        ],
        "label_access_audit": label_audit, "new_main_fits": 0,
        "new_auxiliary_fits": sum(member["origin"] == FIT_ORIGIN for member in members),
        "reused_stage_b_auxiliary_fits": sum(member["origin"] == B_ORIGIN for member in members),
        "charged_training_seconds": math.fsum(member["charged_training_seconds"] for member in members),
        "prediction_and_latent_seconds": math.fsum(member["inference_seconds"] for member in members) + latent_seconds,
        "runtime": "A100 inference; historical RTX main checkpoint; other members match the registered origin",
    }
    seq._write_json_once(receipt_path, receipt)
    return receipt


def run_phase(args, plan, hardware, b_queue, selected_states):
    missing = []
    finished = []
    status = args.output / f"{args.phase}_status.json"
    startup = time.perf_counter()
    for state in selected_states:
        for seed in plan["seeds"]:
            key = f"seed_{seed}_round_{state['round']:02d}"
            if b_queue is not None and not (args.stage_b / "windows" / f"hybrid-{seed}/round_15/round_receipt.json").is_file():
                missing.append(key)
                continue
            atomic_json(status, {"status": "RUNNING", "current": key, "finished": finished, "pending": missing})
            try:
                context = seq.SequentialSeedContext(seed, seq._partition(seed), args.output / f"context_{seed}", PREREG)
                receipt = capture_state(args, context, state, hardware, b_queue)
            except Exception:
                atomic_json(status, {"status": "FAILED", "current": key, "finished": finished, "pending": missing})
                raise
            finished.append({
                "state": key, "receipt_sha256": sha256_file(args.output / key / "receipt.json"),
                "new_auxiliary_fits": receipt["new_auxiliary_fits"],
                "reused_stage_b_auxiliary_fits": receipt["reused_stage_b_auxiliary_fits"],
                "charged_training_seconds": receipt["charged_training_seconds"],
            })
            print(f"COMPLETE ensemble diagnostic {key} K={state['members']}", flush=True)
    metric = "new_auxiliary_fits" if args.phase == "fit" else "reused_stage_b_auxiliary_fits"
    count = sum(item[metric] for item in finished)
    target = plan["fresh_auxiliary_fits" if args.phase == "fit" else metric]
    if count > target or (not missing and count != target):
        raise RuntimeError("completed ensemble phase does not match its frozen fit budget")
    atomic_json(status, {
        "status": "PENDING_STAGE_B_ANCHORS" if missing else "COMPLETE", "phase": args.phase,
        "finished": finished, "pending": missing, "count": count, "target": target,
        "charged_training_seconds": math.fsum(item["charged_training_seconds"] for item in finished),
        "this_invocation_wall_seconds": time.perf_counter() - startup, "test_truth_access_count": 0,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("fit", "reuse-stage-b"), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    for key in ("anchor-root", "lease-root", "output", "a100-stage-a-contract"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--stage-b", type=Path)
    args = parser.parse_args()
    if (args.phase == "reuse-stage-b") != (args.stage_b is not None):
        parser.error("specify --stage-b only for the reuse-stage-b phase")
    args.output = args.output.resolve()
    source_roots = [args.anchor_root, args.lease_root, STUDY, args.a100_stage_a_contract.parent]
    if args.stage_b is not None:
        source_roots.append(args.stage_b)
    if any(args.output.is_relative_to(path.resolve()) for path in source_roots):
        parser.error("diagnostics require isolated output outside protected source directories")
    plan = check_plan()
    packages, stage_a_hash = verify_stage_a(args.a100_stage_a_contract, plan)
    gpu_uuid = bind_cuda_before_runtime(args.gpu)
    if not same_uuid(gpu_uuid, plan["gpu_uuid"]):
        raise RuntimeError("diagnostic fits must use the same physical A100 as the formal A100 block")
    check_inputs()
    hardware = {
        "plan_sha256": PLAN_SHA256, "frozen_config_sha256": sha256_file(STUDY / "FROZEN_CONFIG.json"),
        "gpu_name": plan["gpu_model"], "gpu_uuid": gpu_uuid, "packages": packages,
        "deterministic_algorithms": True, "a100_stage_a_queue_contract_sha256": stage_a_hash,
        "diagnostic_driver_sha256": sha256_file(Path(__file__)),
        "runtime_dependencies_sha256": {name: sha256_file(STUDY / name) for name in ("run_cuda.py", "states.py")},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    selected = [state for state in plan["states"] if state["mode"] == args.phase]
    legacy = legacy_adapter()
    with (args.output / ".ensemble_diagnostics.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seq._write_json_once(args.output / "diagnostic_contract.json", hardware)
        if args.phase == "reuse-stage-b" and not (args.stage_b / "queue_contract.json").is_file():
            atomic_json(args.output / "reuse-stage-b_status.json", {
                "status": "PENDING_STAGE_B_ANCHORS", "phase": args.phase, "finished": [],
                "pending": [f"seed_{seed}_round_15" for seed in plan["seeds"]],
                "count": 0, "target": plan["reused_stage_b_auxiliary_fits"], "test_truth_access_count": 0,
            })
            return
        b_queue = verify_stage_b_queue(args.stage_b, plan, hardware) if args.stage_b is not None else None
        with physical_gpu_lease(args.lease_root, args.gpu) as expected_uuid:
            _, actual_packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            verified_cuda_uuid(device, expected_uuid)
            if (actual_packages != packages or torch.cuda.get_device_name(device) != plan["gpu_model"]
                    or not torch.are_deterministic_algorithms_enabled()):
                raise RuntimeError("diagnostic runtime changed from the same-device deterministic contract")
            with legacy.cuda_adapter(device):
                run_phase(args, plan, hardware, b_queue, selected)


if __name__ == "__main__":
    main()
