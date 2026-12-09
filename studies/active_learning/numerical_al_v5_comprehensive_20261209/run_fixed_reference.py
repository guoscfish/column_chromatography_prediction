"""Run Task C on one qualified EIT GPU with a persistent paired contract."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import fcntl
import json
from pathlib import Path
import shutil
import time
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127 import run_cuda as cuda
from studies.active_learning.numerical_al_v2_20261127.states import PREREG, load_model, snapshot
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import admission, phase_integrity, run_v3
from studies.active_learning.numerical_al_v3_long_horizon_20261129.qualify_second_a100 import checked_fit
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr
from studies.active_learning.numerical_al_v4_method_improvement_20261202.run_v4 import PairedTrajectory

METHODS = ("current_ivr", "fixed_ivr")
WINDOWS = {"late": (1229, 1325), "full": (333, 1485)}
SOURCE_METHOD = "gradient_ivr32"
SEEDS = run_v3.SEEDS
MIN_OPERATION_SECONDS = 420


def read(path):
    return json.loads(path.read_text())


def budget_round(budget):
    return (budget - run_v3.FIRST_BUDGET) // run_v3.BATCH_SIZE


def check_deadline(args):
    if args.deadline_unix is not None and time.time() + MIN_OPERATION_SECONDS >= args.deadline_unix:
        raise TimeoutError("Task C stopped at the pre-operation cutoff; rerun the same output to resume")


def admitted_common(args, context):
    labeled, pool, checkpoint, fit = snapshot(context, args.anchor_root, 0)
    return {"labeled": labeled, "pool": pool, "checkpoint": checkpoint, "fit": fit, "origin": "common_L333",
            "source_receipt_sha256": sha256_file(checkpoint.parent.parent / "contract.json")}


def admit_v3_gradient_origin(args, context, stage, finish, budget):
    """Return the sealed Gradient-IVR source, float32 raw bank and bank SHA for any intermediate V3 budget."""
    initial = admission.admit_trajectory(context, args.anchor_root, args.stage_a, SOURCE_METHOD,
                                         stage["gpu_uuid"], stage["packages"])
    key = f"{SOURCE_METHOD}-{context.seed}"
    route = args.v3 / "rounds" / key
    source = read(route / "source.json")
    expected = {
        "source_receipt_sha256": initial["source_receipt_sha256"],
        "context_hash": stable_hash(context.context_contract),
        "target_scales": context.preprocessing["target_scales"],
        "training": context.training_config(0),
    }
    if any(source[name] != value for name, value in expected.items()):
        raise RuntimeError(f"V3 source contract differs from verified Stage A: {key}")

    labeled, pool = initial["labeled"], initial["pool"]
    ids = context.partition.sample_id.astype(str).to_numpy()
    number = budget_round(budget)
    if 333 + 32 * number != budget or not run_v3.starting_round(SOURCE_METHOD) <= number < budget_round(1485):
        raise ValueError("V3 gradient archive requires an intermediate budget on the 333 + 32r grid")
    validation = context.roles["validation"]
    for index in range(run_v3.starting_round(SOURCE_METHOD), number + 1):
        directory = route / f"round_{index:02d}"
        identity = {"method": SOURCE_METHOD, "seed": context.seed, "round": index,
                    "active_labels": 333 + 32 * index, "test_truth_access_count": 0}
        receipt_path, fit = checked_fit(directory, identity, context, labeled, pool, initial["fit"])
        if index < number:
            labeled, pool, _ = phase_integrity.verify_transition(
                directory, source, identity, receipt_path, labeled, pool, ids, validation)

    terminal = route / "round_36/fit_receipt.json"
    checkpoint = directory / "model/best.pt"
    if (sha256_file(terminal) != finish["terminal_fit_receipts_sha256"][key]
            or sha256_file(checkpoint) != fit["fit"]["checkpoint_sha256"]):
        raise RuntimeError(f"Archived checkpoint or terminal V3 seal differs: {key}")
    archive_q50 = phase_integrity.checked_array(directory, fit, "validation_predictions")[:, (1, 4)]
    current_q50 = cuda.predict(load_model(checkpoint, fit["fit"]["checkpoint_state_hash"]), context, validation)[:, (1, 4)]
    if not np.array_equal(current_q50, archive_q50):
        raise RuntimeError(f"GPU failed exact archived L{budget} q50 forward proof: {key}")

    phase_integrity.verify_transition(directory, source, identity, receipt_path, labeled, pool, ids, validation)
    selection = read(directory / "selection_receipt.json")
    archive_bank_name = "acquisition_artifacts/gradient_bank.npy"
    gradient_path = directory / archive_bank_name
    bank_sha = sha256_file(gradient_path)
    acquisition = selection["acquisition_contract"]
    bank_contract = {
        "source_checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
        "source_checkpoint_state_hash": fit["fit"]["checkpoint_state_hash"],
        "outer_seed": context.seed, "source_round": number, "method": SOURCE_METHOD,
        "ordered_labeled_ids_hash": stable_hash(context.ids(labeled)),
        "ordered_pool_ids_hash": stable_hash(context.ids(pool)),
    }
    if (any(acquisition.get(k) != v for k, v in bank_contract.items())
            or bank_sha != selection["files"][archive_bank_name]
            or bank_sha != acquisition["files"][archive_bank_name]
            or acquisition["audit"]["gradient_backend"]["engine"] != "row"):
        raise RuntimeError(f"Archived gradient has incompatible identity or scaling: {key}")
    normalized = np.load(gradient_path, allow_pickle=False)
    if normalized.shape != (len(labeled) + len(pool), 2, 512) or not np.isfinite(normalized).all():
        raise RuntimeError(f"Archived joint q50 bank has an invalid shape or nonfinite values: {key}")
    archived_positions = run_v3.b32_positions(selection["outgoing_ids"], context.ids(pool))
    original = select_gradient_ivr(normalized, labeled, pool)
    if not np.array_equal(archived_positions, original["selected_candidate_positions"]):
        raise RuntimeError(f"Archived normalized bank failed exact ordered Current-U replay: {key}")
    scales = np.array([context.preprocessing["target_scales"][name] for name in ("V1", "V2")])
    raw = (normalized * scales[None, :, None]).astype(np.float32)
    if not np.array_equal(raw / scales[None, :, None], normalized):
        raise RuntimeError(f"Archived bank does not round-trip through original raw sketch units: {key}")
    return ({"labeled": labeled, "pool": pool, "checkpoint": checkpoint, "fit": fit["fit"],
             "origin": f"V3_IVR_L{budget}", "source_receipt_sha256": sha256_file(receipt_path)}, raw, bank_sha)


def archive_bank_patch(context, admitted, bank, digest):
    expected = ((512, context.seed + cuda.CONFIG["acquisition"]["gradient"]["projection_seed_offset"]),
                admitted["fit"]["checkpoint_sha256"])
    rows = np.r_[admitted["labeled"], admitted["pool"]]

    def exact_bank(model, ctx, current, mapping, checkpoint_sha, **kwargs):
        if ctx is not context or (mapping, checkpoint_sha) != expected or not np.array_equal(rows, current):
            raise RuntimeError("Archived bank may only be used at the verified L1229 anchor")
        return bank, True, {"engine": "archived_exact_row", "archive_normalized_bank_sha256": digest}

    return patch.object(cuda, "current_gradient_bank", exact_bank)


def share_prefix_fit(current, fixed, current_record, pair_sha):
    """Reuse one already trained model on an unbroken, identical ordered prefix."""
    if (current.context is not fixed.context or current.round != fixed.round
            or not np.array_equal(current.labeled, fixed.labeled)
            or not np.array_equal(current.pool, fixed.pool) or not np.array_equal(current.truth, fixed.truth)):
        raise RuntimeError("Prefix sharing requires identical ordered training examples and round RNG")
    path = fixed.directory / "fit_receipt.json"
    if path.is_file():
        record = fixed.fit_current()
        if record.get("prefix_fit_source_sha256") != sha256_file(current.directory / "fit_receipt.json"):
            raise RuntimeError("Previously sealed prefix fit references a different current arm")
        return record
    fixed.directory.mkdir(parents=True, exist_ok=True)
    for name, expected in current_record["files"].items():
        source, target = current.directory / name, fixed.directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            temporary = target.with_name(f".prefix-{uuid4().hex}.tmp")
            shutil.copyfile(source, temporary)
            temporary.replace(target)
        if sha256_file(target) != expected:
            raise RuntimeError(f"Copied prefix artifact differs: {target}")
    record = {
        **current_record, **fixed.round_identity(), "reused_stage_a": False,
        "reused_identical_ordered_prefix": True,
        "prefix_fit_source_sha256": sha256_file(current.directory / "fit_receipt.json"),
        "two_arm_seal_sha256": pair_sha, "fit_wall_seconds": 0,
        "diagnostic_wall_seconds": 0, "training_timing": {},
    }
    fixed.verify_fit(record)
    seq._write_json_once(path, record)
    return record


def run_seed(args, context, stage, completion, first, last):
    check_deadline(args)
    if args.mode == "late":
        admitted, archive_bank, bank_sha = admit_v3_gradient_origin(args, context, stage, completion, WINDOWS["late"][0])
    else:
        admitted, archive_bank, bank_sha = admitted_common(args, context), None, None
    root = args.output / f"seed_{context.seed}"
    root.mkdir(exist_ok=True)
    arms_root = args.output / "rounds" / f"seed_{context.seed}"
    current, fixed = (PairedTrajectory(method, context, arms_root / method, args.anchor_root, admitted, first, {})
                      for method in METHODS)
    equal_prefix = True
    results = []
    pair_rows = []
    for index in range(first, last + 1):
        check_deadline(args)
        fits = current.fit_current(), fixed.fit_current()
        for arm, fit in zip((current, fixed), fits, strict=True):
            results.append({
                "seed": arm.seed, "method": arm.method, "budget": len(arm.labeled),
                **fit["validation"], "training_wall_seconds": fit["fit_wall_seconds"],
                "new_full_fit": index > first and not fit.get("reused_identical_ordered_prefix", False),
                "fit_sha256": sha256_file(arm.directory / "fit_receipt.json"),
            })
        if index == last:
            break
        archive = archive_bank_patch(context, admitted, archive_bank, bank_sha) if index == first and archive_bank is not None else nullcontext()
        with archive:
            choices = []
            for arm, fit in zip((current, fixed), fits, strict=True):
                check_deadline(args)
                choices.append(arm.select(fit))
        same_choice = choices[0]["outgoing_ids"] == choices[1]["outgoing_ids"]
        if equal_prefix:
            if (fits[0]["fit"]["checkpoint_sha256"] != fits[1]["fit"]["checkpoint_sha256"]
                    or not np.array_equal(current.labeled, fixed.labeled) or not np.array_equal(current.pool, fixed.pool)):
                raise RuntimeError("Detected an unrecorded departure from the common trajectory prefix")
            equal_prefix = same_choice
        pair_path = root / f"paired_round_{index:02d}.json"
        seq._write_json_once(pair_path, {
            "seed": context.seed, "source_budget": 333 + 32 * index, "current_and_fixed_ordered_B32_equal": same_choice,
            "reuse_next_fit": equal_prefix, "arms": {
                arm.method: sha256_file(arm.directory / "selection_receipt.json") for arm in (current, fixed)},
            "test_truth_access_count": 0})
        pair_rows.append(sha256_file(pair_path))
        for arm, choice in zip((current, fixed), choices, strict=True):
            arm.reveal_next(choice)
        if equal_prefix:
            check_deadline(args)
            trained = current.fit_current()
            share_prefix_fit(current, fixed, trained, sha256_file(pair_path))
        print(f"PAIR_SEALED seed={context.seed} source_L={333 + 32 * index} same_order={same_choice}", flush=True)
    seq._write_json_once(root / "complete.json", {
        "seed": context.seed, "mode": args.mode, "test_truth_access_count": 0, "pair_seals_sha256": pair_rows,
        "per_round_metrics": results, "new_full_fits": sum(row["new_full_fit"] for row in results)})
    print(f"CASE_COMPLETE seed={context.seed} mode={args.mode}", flush=True)


def main():
    from .runtime import qualified_device

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "v3", "stage-a", "anchor-root", "lease-file", "hardware-parity", "parity-source"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--archive-authorization", type=Path)
    parser.add_argument("--mode", choices=WINDOWS, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--deadline-unix", type=int)
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    args = parser.parse_args()
    if args.mode == "late" and args.archive_authorization is None:
        parser.error("late mode requires the archived V3 L1485 extension authorization")
    seeds = args.seed or list(SEEDS)
    if len(set(seeds)) != len(seeds):
        parser.error("duplicate seed")
    run_v3.verify_release_paths(args.output, args.stage_a, args.anchor_root, args.lease_file.parent)
    if args.output.is_relative_to(args.v3) or args.v3.is_relative_to(args.output):
        parser.error("Task C output must be separate from the historical V3 root")
    stage_path = args.stage_a / "queue_contract.json"
    stage = read(stage_path)
    run_v3.verify_frozen_config(stage)
    completion_path, completion = None, None
    if args.mode == "late":
        completion_path, completion = phase_integrity.phase_completion(args.v3, 1485, run_v3.METHODS)
        phase_integrity.verify_extension_completion(args.v3, completion, args.archive_authorization)
    args.output.mkdir(parents=True, exist_ok=True)
    first, last = map(budget_round, WINDOWS[args.mode])
    with (args.output / ".worker.lock").open("a") as output_lock, qualified_device(args) as qualification, threadpool_limits(2):
        fcntl.flock(output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seq._write_json_once(args.output / "contract.json", {
            "mode": args.mode, "seeds": seeds, "window": list(WINDOWS[args.mode]), "methods": list(METHODS),
            "worker_sha256": sha256_file(Path(__file__)), "stage_a_sha256": sha256_file(stage_path),
            "V3_completion_sha256": sha256_file(completion_path) if completion_path else None,
            "maximum_main_fits": (last - first) * len(seeds) * 2, "batch_size": 32,
            "qualification": qualification, "test_truth_access_count": 0, "paid_llm_calls": 0})
        for seed in seeds:
            if (args.output / f"seed_{seed}/complete.json").is_file():
                continue
            check_deadline(args)
            context = seq.SequentialSeedContext(
                seed, admission.formal_partition(seed), args.output / "contexts" / str(seed), PREREG)
            run_seed(args, context, stage, completion, first, last)
        rows = [row for seed in seeds for row in read(args.output / f"seed_{seed}/complete.json")["per_round_metrics"]]
        with (args.output / "per_round.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        seq._write_json_once(args.output / "complete.json", {
            "seeds": seeds, "method_count": len(METHODS), "completed_points": len(rows),
            "new_full_fits": sum(row["new_full_fit"] for row in rows), "test_truth_access_count": 0,
            "per_round_sha256": sha256_file(args.output / "per_round.csv")})


if __name__ == "__main__":
    main()
