"""Run C2 Fixed-U0 with an independently qualified, archived Current-U comparator."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import fcntl
import hashlib
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import admission, phase_integrity, run_v3
from studies.active_learning.numerical_al_v3_long_horizon_20261129.qualify_second_a100 import checked_fit
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr

from .run_fixed_reference import (
    METHODS, PREREG, SEEDS, SOURCE_METHOD, WINDOWS, PairedTrajectory, admitted_common, budget_round,
    check_deadline, read,
)
from .runtime import add_device_arguments, qualified_device
from .verify_fixed_reference_control import verify, require_reuse_proof

FIRST_BUDGET, LAST_BUDGET = WINDOWS["full"]
LAST_ROUND = budget_round(LAST_BUDGET)
BATCH = run_v3.BATCH_SIZE
V3_FIRST_ROUND = run_v3.starting_round(SOURCE_METHOD)
BANK = "acquisition_artifacts/gradient_bank.npy"


@dataclass
class ControlPoint:
    prediction: np.ndarray | None
    validation: dict
    provenance: dict


def replay_ordered_batch(directory, contract, labeled, pool, requested, context, fit):
    """Replay Current-U over the authenticated ordered L/U bank, with original IVR constants."""
    expected = {"method": SOURCE_METHOD, "outer_seed": context.seed,
                "source_round": budget_round(len(labeled)), "source_checkpoint_sha256": fit["checkpoint_sha256"],
                "source_checkpoint_state_hash": fit["checkpoint_state_hash"],
                "ordered_labeled_ids_hash": stable_hash(context.ids(labeled)),
                "ordered_pool_ids_hash": stable_hash(context.ids(pool)),
                "selected_ids_ordered_hash": stable_hash(requested)}
    path = directory / BANK
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if (any(contract.get(name) != value for name, value in expected.items())
            or contract["files"][BANK] != digest
            or contract["audit"]["gradient_backend"]["engine"] != "row"):
        raise RuntimeError(f"Archive gradient bank has the wrong source, order or engine: {directory}")
    bank = np.load(BytesIO(data), allow_pickle=False)
    if bank.shape != (len(labeled) + len(pool), 2, 512) or not np.isfinite(bank).all():
        raise RuntimeError(f"Archive gradient bank has invalid shape or values: {directory}")
    positions = select_gradient_ivr(bank, labeled, pool)["selected_candidate_positions"]
    if context.ids(pool[positions]) != requested:
        raise RuntimeError(f"Archive cannot reproduce the production Current-U ordered B32: {directory}")
    return digest


def check_splice(context, archive_source, splice_fit, splice_path, admitted):
    expected = {"source_receipt_sha256": admitted["source_receipt_sha256"],
                "checkpoint_sha256": admitted["fit"]["checkpoint_sha256"],
                "checkpoint_state_hash": admitted["fit"]["checkpoint_state_hash"],
                "context_hash": stable_hash(context.context_contract),
                "target_scales": context.preprocessing["target_scales"], "training": context.training_config(0)}
    if (any(archive_source.get(name) != value for name, value in expected.items())
            or splice_fit["source_fit_receipt_sha256"] != admitted["source_receipt_sha256"]
            or splice_fit["fit"] != admitted["fit"]
            or any(not np.isclose(splice_fit["validation"][name], value, atol=2e-7, rtol=0)
                   for name, value in admitted["validation"].items())):
        raise RuntimeError(f"Stage A to V3 ordered L429 splice differs: {splice_path}")


def inspect_archive(args, context, stage, common):
    """Admit the 37 historical points and replay every archived acquisition on CPU."""
    admitted = admission.admit_trajectory(context, args.anchor_root, args.stage_a, SOURCE_METHOD,
                                         stage["gpu_uuid"], stage["packages"])
    key = f"{SOURCE_METHOD}-{context.seed}"
    route = args.v3 / "rounds" / key
    source_path = route / "source.json"
    source = read(source_path)
    labeled, pool = common["labeled"], common["pool"]
    ids = context.partition.sample_id.astype(str).to_numpy()
    validation = context.roles["validation"]
    control = []
    for index, receipt in enumerate(admitted["previous_rounds"][:V3_FIRST_ROUND]):
        check_deadline(args)
        directory = args.stage_a / "windows" / key / f"round_{index:02d}"
        choice_path = directory / "acquisition_artifacts/contract.json"
        choice = read(choice_path)
        bank_sha = replay_ordered_batch(directory, choice, labeled, pool, receipt["outgoing_ids"], context, receipt["fit"])
        if receipt["files"][BANK] != bank_sha:
            raise RuntimeError(f"Stage A gradient bank differs from its outer seal: {directory}")
        prediction = None
        if index:
            table = pd.read_csv(directory / "model/predictions.csv.gz", dtype={"sample_id": str})
            if table.sample_id.tolist() != context.ids(validation):
                raise RuntimeError(f"Archive validation order differs: {directory}")
            prediction = table[admission.PREDICTIONS].to_numpy(dtype=np.float32)
        elif receipt["fit"] != common["fit"]:
            raise RuntimeError("Stage A does not use the identical original L333 checkpoint")
        control.append(ControlPoint(prediction, receipt["validation"], {
            "origin": "V2_Stage_A", "path": str(directory),
            "fit_receipt_sha256": sha256_file(directory / "round_receipt.json"),
            "checkpoint_sha256": receipt["fit"]["checkpoint_sha256"],
            "checkpoint_state_hash": receipt["fit"]["checkpoint_state_hash"],
            "selection_receipt_sha256": sha256_file(choice_path), "ordered_B32_sha256": stable_hash(receipt["outgoing_ids"]),
            "archived_gradient_sha256": bank_sha,
        }))
        positions = run_v3.b32_positions(receipt["outgoing_ids"], context.ids(pool))
        labeled, pool = np.r_[labeled, pool[positions]], np.delete(pool, positions)

    if not (np.array_equal(labeled, admitted["labeled"]) and np.array_equal(pool, admitted["pool"])):
        raise RuntimeError(f"Stage A authorized ordered transitions do not reach L429 for {key}")
    for index in range(V3_FIRST_ROUND, LAST_ROUND + 1):
        check_deadline(args)
        directory = route / f"round_{index:02d}"
        identity = {"method": SOURCE_METHOD, "seed": context.seed, "round": index,
                    "active_labels": FIRST_BUDGET + BATCH * index, "test_truth_access_count": 0}
        receipt_path, receipt = checked_fit(directory, identity, context, labeled, pool, admitted["fit"])
        fit = receipt["fit"]
        if sha256_file(directory / "model/best.pt") != fit["checkpoint_sha256"]:
            raise RuntimeError(f"Archive checkpoint bytes disagree with the fit: {directory}")
        if index == V3_FIRST_ROUND:
            check_splice(context, source, receipt, receipt_path, admitted)
        provenance = {"origin": "V3", "path": str(directory), "fit_receipt_sha256": sha256_file(receipt_path),
                      "checkpoint_sha256": fit["checkpoint_sha256"], "checkpoint_state_hash": fit["checkpoint_state_hash"]}
        prediction = phase_integrity.checked_array(directory, receipt, "validation_predictions")
        if index < LAST_ROUND:
            path = directory / "selection_receipt.json"
            selection = read(path)
            bank_sha = replay_ordered_batch(directory, selection["acquisition_contract"], labeled, pool,
                                            selection["outgoing_ids"], context, fit)
            if selection["files"][BANK] != bank_sha:
                raise RuntimeError(f"V3 gradient bank differs from its outer seal: {directory}")
            labeled, pool, _ = phase_integrity.verify_transition(directory, source, identity, receipt_path,
                                                                   labeled, pool, ids, validation)
            provenance.update(selection_receipt_sha256=sha256_file(path), archived_gradient_sha256=bank_sha,
                              ordered_B32_sha256=stable_hash(selection["outgoing_ids"]),
                              reveal_receipt_sha256=sha256_file(directory / "reveal_receipt.json"))
        control.append(ControlPoint(prediction, receipt["validation"], provenance))
    return control


def persist_control(directory, point, index, context, anchor_prediction):
    prediction = anchor_prediction if index == 0 else point.prediction
    indices = context.roles["validation"]
    metrics = point_metrics(context.validation_truth, prediction, context.preprocessing["target_scales"])
    if (prediction.shape != (len(indices), 6) or not metrics["all_outputs_finite"]
            or not all(np.isclose(value, point.validation[name], atol=2e-7, rtol=0) for name, value in metrics.items())):
        raise RuntimeError(f"Archived Current-U predictions do not reproduce development metrics: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for stem, array in (("validation_indices", indices), ("validation_predictions", prediction)):
        path = directory / f"{stem}.npy"
        if path.exists():
            if not np.array_equal(np.load(path, allow_pickle=False), array):
                raise RuntimeError(f"Resumed archived Current-U payload differs: {path}")
        else:
            temporary = directory / f".{uuid4().hex}.npy"
            np.save(temporary, array, allow_pickle=False)
            temporary.replace(path)
        files[path.name] = sha256_file(path)
    path = directory / "fit_receipt.json"
    seq._write_json_once(path, {"method": "current_ivr", "seed": context.seed, "round": index,
                                "active_labels": FIRST_BUDGET + BATCH * index, "validation": metrics, "files": files,
                                "archived_control": point.provenance, "test_truth_access_count": 0,
                                "fit_wall_seconds": 0, "training_timing": {}})
    return {"seed": context.seed, "method": "current_ivr", "budget": FIRST_BUDGET + BATCH * index, **metrics,
            "training_wall_seconds": 0, "new_full_fit": False, "fit_sha256": sha256_file(path)}


def run_fixed(args, context, admitted, control, proof_sha):
    root = args.output / f"seed_{context.seed}"
    root.mkdir(exist_ok=True)
    arms = args.output / "rounds" / f"seed_{context.seed}"
    control_route = arms / "current_ivr"
    control_route.mkdir(parents=True, exist_ok=True)
    seq._write_json_once(control_route / "source.json", {
        "source_origin": "verified_V2_Stage_A_and_V3_Current_U", "reuse_proof_sha256": proof_sha,
        "target_scales": context.preprocessing["target_scales"], "test_truth_access_count": 0,
    })
    fixed = PairedTrajectory("fixed_ivr", context, arms / "fixed_ivr", args.anchor_root, admitted, 0, {})
    rows, seals = [], []
    for index, point in enumerate(control):
        check_deadline(args)
        fit = fixed.fit_current()
        payload = phase_integrity.checked_array(fixed.directory, fit, "validation_predictions") if index == 0 else None
        archive = persist_control(control_route / f"round_{index:02d}", point, index, context, payload)
        rows.extend([archive, {"seed": fixed.seed, "method": fixed.method, "budget": len(fixed.labeled),
                              **fit["validation"], "training_wall_seconds": fit["fit_wall_seconds"],
                              "new_full_fit": index > 0, "fit_sha256": sha256_file(fixed.directory / "fit_receipt.json")}])
        if index < LAST_ROUND:
            check_deadline(args)
            choice = fixed.select(fit)
            seal = root / f"paired_round_{index:02d}.json"
            seq._write_json_once(seal, {"seed": fixed.seed, "source_budget": len(fixed.labeled),
                                        "historical_current_u_selection_sha256": point.provenance["selection_receipt_sha256"],
                                        "fixed_selection_sha256": sha256_file(fixed.directory / "selection_receipt.json"),
                                        "test_truth_access_count": 0})
            seals.append(sha256_file(seal))
            fixed.reveal_next(choice)
        print(f"CONTROL_REUSE_POINT seed={fixed.seed} L={FIRST_BUDGET + BATCH * index}", flush=True)
    seq._write_json_once(root / "complete.json", {"seed": fixed.seed, "mode": "full", "pair_seals_sha256": seals,
                                               "per_round_metrics": rows, "new_full_fits": LAST_ROUND,
                                               "test_truth_access_count": 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "v3", "stage-a", "anchor-root", "archive-authorization", "late"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    add_device_arguments(parser)
    parser.add_argument("--deadline-unix", type=int)
    parser.add_argument("--prove-only", action="store_true", help="Admit C1 and the ordered archive on CPU without CUDA")
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    run_v3.verify_release_paths(args.output, args.stage_a, args.anchor_root, args.lease_file.parent)
    for protected in (args.v3, args.late, args.archive_authorization, args.hardware_parity, args.parity_source):
        if args.output.is_relative_to(protected) or protected.is_relative_to(args.output):
            parser.error(f"output overlaps a protected input: {protected}")
    args.output.mkdir(parents=True, exist_ok=True)
    stage_path = args.stage_a / "queue_contract.json"
    stage = read(stage_path)
    run_v3.verify_frozen_config(stage)
    parity_sha, stage_sha = sha256_file(args.hardware_parity), sha256_file(stage_path)
    uuid = args.lease_file.parent.name
    with (args.output / ".worker.lock").open("a") as lock, threadpool_limits(2):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract_path = args.output / "contract.json"
        if contract_path.is_file() and "control_reuse_proof_sha256" not in read(contract_path):
            raise RuntimeError("Archived Current-U reuse needs its own C2 output directory")
        check_deadline(args)
        proof = verify(args.v3, args.archive_authorization, args.late, uuid, hardware_parity_sha256=parity_sha,
                       stage_a_sha256=stage_sha)
        require_reuse_proof(proof)
        cases = []
        for seed in SEEDS:
            context = seq.SequentialSeedContext(seed, admission.formal_partition(seed), args.output / "contexts" / str(seed), PREREG)
            common = admitted_common(args, context)
            control = inspect_archive(args, context, stage, common)
            if len(control) != LAST_ROUND + 1:
                raise RuntimeError(f"Incomplete L333–L1485 archived control for seed {seed}")
            cases.append((seed, control))
            print(f"CONTROL_REUSE_ADMITTED seed={seed} points={len(control)}", flush=True)
        del context
        proof_path = args.output / "control_reuse_proof.json"
        seq._write_json_once(proof_path, {**proof, "status": "PASS", "stage_a_sha256": stage_sha,
                                         "ordered_archive_routes": {str(seed): [point.provenance for point in control]
                                                                    for seed, control in cases}})
        if args.prove_only:
            return
        with qualified_device(args) as qualification:
            if qualification != proof["qualification"]:
                raise RuntimeError("C1 archive parity must match the active C2 physical GPU and software qualification")
            seq._write_json_once(contract_path, {"mode": "full", "seeds": list(SEEDS), "methods": list(METHODS),
                                 "window": list(WINDOWS["full"]), "worker_sha256": sha256_file(Path(__file__)),
                                 "control_reuse_proof_sha256": sha256_file(proof_path), "qualification": qualification,
                                 "maximum_main_fits": len(SEEDS) * LAST_ROUND, "test_truth_access_count": 0, "paid_llm_calls": 0})
            for seed, control in cases:
                if (args.output / f"seed_{seed}" / "complete.json").is_file():
                    continue
                check_deadline(args)
                context = seq.SequentialSeedContext(seed, admission.formal_partition(seed), args.output / "contexts" / str(seed), PREREG)
                run_fixed(args, context, admitted_common(args, context), control, sha256_file(proof_path))
                del context
        rows = [row for seed in SEEDS for row in read(args.output / f"seed_{seed}/complete.json")["per_round_metrics"]]
        path = args.output / "per_round.csv"
        temporary = path.with_name(f".{uuid4().hex}.csv")
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
        seq._write_json_once(args.output / "complete.json", {"seeds": list(SEEDS), "method_count": len(METHODS),
                             "completed_points": len(rows), "new_full_fits": sum(row["new_full_fit"] for row in rows),
                             "test_truth_access_count": 0, "per_round_sha256": sha256_file(path)})


if __name__ == "__main__":
    main()
