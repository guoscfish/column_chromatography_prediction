"""Admit a validation-only V3 start from the sealed same-card Stage A archive."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.cache import array_hash
from src.qgeognn_al.active_learning_v2.gradient_features import state_dict_hash
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.active_learning_v2.runner import hashlib_sha
from src.qgeognn_al.active_learning_v2.sequential_acquisition import (
    deterministic_random_permutation,
    validate_trajectory_transition,
)
from src.qgeognn_al.active_learning_v2.sequential_protocol import package_versions
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.models import load_predictor_checkpoint
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical.states import (
    CONFIG, LEGACY_INPUT, PREREG, STUDY, check_inputs, snapshot,
)


REFERENCE = STUDY / "stage_a_receipts.zip"
REFERENCE_SHA256 = "7b299d73f521ef208f0ee8be32d190ca709f159a84bd964c2fb0f1a408348723"
METHODS = ("gradient_ivr32", "hybrid", "random", "fixed_chemical32", "core_set32", "cw_lcmd")
SEEDS = tuple(CONFIG["stage_a"]["seeds"])
BUDGETS = CONFIG["stage_a"]["budgets"]
PILOT_RUNNER_SHA256 = "da5804da3fb22d45103ce27c5f8c5145de90ae0c0950bfb884614aaf1b92fced"
PREDICTIONS = [f"{endpoint}_{quantile}" for endpoint in ("V1", "V2") for quantile in ("q10", "q50", "q90")]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text())


def digest(path, expected, what):
    require(path.is_file(), f"missing {what}: {path}")
    actual = sha256_file(path)
    require(actual == expected, f"{what} bytes differ: {path}")
    return actual


def gpu_key(uuid):
    return str(uuid).lower().removeprefix("gpu-")


def formal_partition(seed):
    """Bind the sequential split byte-for-byte to the formal CUDA source map."""
    split = seq.STUDY / "splits" / f"row_seed_{seed}.csv"
    name = f"studies/active_learning/{seq.STUDY.name}/splits/{split.name}"
    digest(split, LEGACY_INPUT["sha256"][name], "formal Row split")
    return seq._partition(seed)


def _reference():
    digest(REFERENCE, REFERENCE_SHA256, "Stage A receipt archive")
    return ZipFile(REFERENCE)


def _queue():
    with _reference() as archive:
        return json.loads(archive.read("queue_contract.json"))


def _archive_rounds(method, seed):
    """Read original JSON bytes so the same per-round and live comparisons still apply."""
    key = f"{method}-{seed}"
    with _reference() as archive:
        sealed = json.loads(archive.read("local_response/local_response_audit.json"))
        require(sealed["frozen_config_sha256"] == sha256_file(STUDY / "FROZEN_CONFIG.json")
                and sealed["test_truth_access_count"] == 0, "Stage A reference audit changed")
        round_hashes = sealed["verified_window_round_receipts"][key]
        require(len(round_hashes) == len(BUDGETS), f"incomplete archived rounds: {key}")
        contracts = {name: archive.read(f"windows/{key}/{name}")
                     for name in ("run_contract.json", "completed.json")}
        rounds = []
        for index, expected in enumerate(round_hashes):
            data = archive.read(f"windows/{key}/round_{index:02d}/round_receipt.json")
            require(sha256(data).hexdigest() == expected, f"archived round differs: {key}/{index}")
            rounds.append(json.loads(data))
    return contracts, round_hashes, rounds


def _advance(context, labeled, pool, batch):
    old_l, old_u = context.ids(labeled), context.ids(pool)
    require(len(batch) == 32 and len(set(batch)) == 32 and set(batch) <= set(old_u),
            "archived decision is not a unique B32 subset of current U")
    u_index = dict(zip(old_u, pool, strict=True))
    moved = np.asarray([u_index[sample_id] for sample_id in batch], dtype=int)
    next_l = np.r_[labeled, moved]
    next_u = pool[~np.isin(pool, moved)]
    validate_trajectory_transition(old_l, old_u, batch, context.ids(next_l), context.ids(next_u))
    return next_l, next_u


def _verify_selection(path, receipt, context, labeled, pool, round_index):
    artifact = path / "acquisition_artifacts"
    contract_path = artifact / "contract.json"
    csv_path = artifact / "selected_next_batch.csv"
    for item in (contract_path, csv_path):
        digest(item, receipt["files"][str(item.relative_to(path))], "protected acquisition artifact")
    contract = read_json(contract_path)
    table = pd.read_csv(csv_path, dtype={"sample_id": str})
    batch = receipt["outgoing_ids"]
    require(stable_hash(contract) == receipt["acquisition_contract_hash"]
            and contract["selected_ids_ordered_hash"] == stable_hash(batch)
            and table.sample_id.tolist() == batch and table.selection_order.tolist() == list(range(32)),
            "ordered selection bytes or contract differ")
    info = contract.get("input", contract)
    method = receipt["method"]
    fit = receipt["fit"]
    listed_l, listed_u = context.ids(labeled), context.ids(pool)
    require((info["method"], info["outer_seed"], info["source_round"]) == (method, context.seed, round_index),
            "selection belongs to another trajectory")
    if method == "cw_lcmd":
        binding = (info["ordered_current_ids_hash"] == stable_hash(listed_l + listed_u)
                   and info["L_t_ids_hash"] == ids_hash(listed_l) and info["U_t_ids_hash"] == ids_hash(listed_u)
                   and info["evaluation_checkpoint_sha256"] == fit["checkpoint_sha256"]
                   and info["evaluation_checkpoint_state_hash"] == fit["checkpoint_state_hash"]
                   and info["test_truth_access_count"] == 0)
        positions = table.previous_U_t_position.to_numpy(dtype=int)
    else:
        binding = (info["ordered_labeled_ids_hash"] == stable_hash(listed_l)
                   and info["ordered_pool_ids_hash"] == stable_hash(listed_u)
                   and info["source_checkpoint_sha256"] == fit["checkpoint_sha256"]
                   and info["source_checkpoint_state_hash"] == fit["checkpoint_state_hash"])
        positions = table.pool_position.to_numpy(dtype=int)
    require(binding and np.all((positions >= 0) & (positions < len(pool)))
            and np.array_equal(table.canonical_index.to_numpy(dtype=int), pool[positions])
            and context.ids(pool[positions]) == batch, "ordered L/U, checkpoint or canonical mapping differs")


def _fit_contract(context, context_hash, method, round_index, labeled, truth, fit):
    """Recompute the CUDA adapter's unmodified fit contract without fitting."""
    train_ids = context.ids(labeled)
    validation = context.roles["validation"]
    validation_ids = context.ids(validation)
    return hashlib_sha({
        "study": seq.STUDY.name, "context_hash": context_hash,
        "method": method, "round": round_index, "member": 0,
        "train_sample_ids": train_ids, "validation_sample_ids": validation_ids,
        "L_t_ids_hash": ids_hash(train_ids), "prediction_role": "current_U_t",
        "initialization_seed": fit["initialization_seed"], "initialization_hash": fit["initialization_hash"],
        "train_ids_hash": ids_hash(train_ids), "validation_ids_hash": ids_hash(validation_ids),
        "training_config": context.training_config(), "preprocessing": context.preprocessing,
        "normalization": asdict(context.normalization),
        "train_truth_hash": array_hash(np.asarray(truth, dtype=np.float32)),
        "validation_truth_hash": array_hash(np.asarray(context.validation_truth, dtype=np.float32)),
        "ordered_train_ids": train_ids, "ordered_validation_ids": validation_ids,
        "ordered_train_indices": [int(value) for value in labeled],
        "ordered_validation_indices": [int(value) for value in validation],
        "prediction_sample_ids": validation_ids, "prediction_indices": [int(value) for value in validation],
    })


def _verify_fit(path, context, context_hash, labeled, truth, receipt):
    model_dir = path / "model"
    for name in ("best.pt", "fit_audit.json", "history.csv", "predictions.csv.gz"):
        digest(model_dir / name, receipt["files"][f"model/{name}"], "protected main fit artifact")
    fit = receipt["fit"]
    saved = read_json(model_dir / "fit_audit.json")
    expected = _fit_contract(context, context_hash, fit["method"], fit["round"], labeled, truth, fit)
    require(all(fit.get(key) == value for key, value in saved.items()) and fit["fit_contract_hash"] == expected
            and fit["checkpoint_sha256"] == receipt["files"]["model/best.pt"]
            and fit["prediction_sha256"] == receipt["files"]["model/predictions.csv.gz"],
            "fit archive or reconstructed training contract differs")
    history = pd.read_csv(model_dir / "history.csv")
    scores = history.validation_selection_score.to_numpy(dtype=float)
    require(len(scores) == fit["epochs_run"] and np.isfinite(scores).all()
            and int(history.epoch.iloc[int(np.argmin(scores))]) == fit["best_epoch"]
            and np.isclose(scores.min(), fit["best_validation_combined_normalized_rmse"], rtol=0, atol=2e-12),
            "archived validation checkpoint is not the recorded earliest minimum")
    prediction = pd.read_csv(model_dir / "predictions.csv.gz", dtype={"sample_id": str})
    expected_ids = context.ids(context.roles["validation"])
    require(prediction.sample_id.tolist() == expected_ids, "archived validation predictions have changed order")
    calculated = point_metrics(context.validation_truth, prediction[PREDICTIONS].to_numpy(dtype=np.float32),
                               context.preprocessing["target_scales"])
    require(calculated["all_outputs_finite"] and all(
        np.isclose(calculated[key], value, rtol=0, atol=2e-7) for key, value in receipt["validation"].items()
    ), "validation metrics cannot be reproduced from archived predictions")


def _bound_state(role, checkpoint, expected):
    require(state_dict_hash(load_predictor_checkpoint(checkpoint)) == expected,
            f"{role} checkpoint tensor-state differs: {checkpoint}")


def _replay(context, anchor_root, stage_a_root, method, gpu_uuid, packages):
    seed = context.seed
    require(method in METHODS and seed in SEEDS, "method or seed is outside this experiment")
    queue = _queue()
    require(gpu_key(gpu_uuid) == gpu_key(queue["gpu_uuid"]) and packages == queue["packages"],
            "physical UUID or CUDA package versions differ from the sealed Stage A")
    labeled, pool, checkpoint, anchor = snapshot(context, anchor_root, 0)
    require(anchor["checkpoint_sha256"] == queue["anchor_checkpoint_sha256"][str(seed)]
            and anchor["initialization_seed"] == seq.initialization_seed(seed, 0), "common L333 binding differs")
    _bound_state("common L333", checkpoint, anchor["checkpoint_state_hash"])

    if method == "fixed_chemical32":
        _, hashes, rounds = _archive_rounds("random", seed)
        initial = rounds[0]
        require(initial["fit"] == anchor, "Fixed Chemical common checkpoint differs from A100 Stage A")
        return {"labeled": labeled, "pool": pool, "checkpoint": checkpoint, "fit": anchor,
                "validation": initial["validation"], "source_round_hash": stable_hash(anchor),
                "source_receipt_sha256": hashes[0], "previous_rounds": [initial], "start_budget": 333}

    contracts, hashes, rounds = _archive_rounds(method, seed)
    run = json.loads(contracts["run_contract.json"])
    completed = json.loads(contracts["completed.json"])
    require(run["method"] == method and run["seed"] == seed and run["stage"] == "A"
            and run["budgets"] == BUDGETS and run["source_round_hash"] == stable_hash(anchor)
            and run["source_checkpoint_sha256"] == anchor["checkpoint_sha256"]
            and run["training"] == context.training_config()
            and run["protocol_sha256"] == queue["frozen_config_sha256"]
            and gpu_key(run["gpu_uuid"]) == gpu_key(queue["gpu_uuid"])
            and run["gpu"] == queue["gpu"] and run["cuda_environment"] == queue["packages"]
            and run["vjp_proof_sha256"] is None and run["test_label_access_count"] == 0,
            "Stage A trajectory run contract does not match the frozen common anchor and environment")
    kernel_names = ("states.py", "gradients.py", "posterior.py", "numerical_selectors.py")
    source_hashes = run["study_source_sha256"]
    for name in kernel_names:
        digest(STUDY / name, source_hashes[name], "frozen Stage A kernel")
    current_runner = sha256_file(STUDY / "run_cuda.py")
    require(source_hashes["run_cuda.py"] == current_runner
            or ((method, seed) == ("hybrid", 157) and source_hashes["run_cuda.py"] == PILOT_RUNNER_SHA256),
            "archive used an unqualified V2 runner")
    require([completed[key] for key in ("main_fits", "auxiliary_new_fits", "auxiliary_reused_fits")]
            == ([3, 4, 2] if method == "hybrid" else [3, 0, 0]), "unexpected archived fit charges")
    audit = completed["label_access_audit"]
    require([item["roles"] for item in audit] == ["l0", "validation", "u0", "u0", "u0"],
            "unexpected roles in archived label access")
    for role, event in zip(("l0", "validation"), audit[:2], strict=True):
        ids = context.ids(context.roles[role])
        require(event["purpose"] == "initial_fit" and event["requested_rows"] == len(ids)
                and event["requested_ids_hash"] == ids_hash(ids), "initial observables differ from sealed support")

    live = stage_a_root / "windows" / f"{method}-{seed}" if stage_a_root is not None else None
    if live is not None:
        for name, data in contracts.items():
            digest(live / name, sha256(data).hexdigest(), "same-card archive receipt")
        context_record = read_json(live / "context/context.json")
        old_context = context_record["contract"]
        comparable = tuple(key for key in context.context_contract if key != "preregistration_commit")
        require(context_record["test_truth_access_count"] == 0 and old_context["preregistration_commit"] == PREREG
                and context_record["contract_hash"] == stable_hash(old_context)
                and all(old_context[key] == context.context_contract[key] for key in comparable),
                "Stage A preprocessing, split, code or context differs")
        store = context.new_method_store()
        truth = context.l0_truth.copy()
        revealed = []

    permutation = (deterministic_random_permutation(context.ids(context.roles["u0"]), seed)
                   if method == "random" else None)
    validation_hash = ids_hash(context.ids(context.roles["validation"]))
    for index, receipt in enumerate(rounds):
        fit = receipt["fit"]
        l_ids, u_ids = context.ids(labeled), context.ids(pool)
        require((receipt["method"], receipt["seed"], receipt["active_labels"], receipt["stage"])
                == (method, seed, BUDGETS[index], "A") and len(labeled) == BUDGETS[index]
                and receipt["labeled_ids_hash"] == ids_hash(l_ids) and receipt["pool_ids_hash"] == ids_hash(u_ids)
                and receipt["validation"]["all_outputs_finite"] and receipt["test_truth_access_count"] == 0
                and fit["initialization_hash"] == anchor["initialization_hash"], "archived round state differs")
        if index:
            require((fit["method"], fit["outer_seed"], fit["round"], fit["member"], fit["train_rows"])
                    == (method, seed, index, 0, len(labeled))
                    and fit["train_ids_hash"] == ids_hash(l_ids) and fit["validation_ids_hash"] == validation_hash
                    and fit["initialization_seed"] == anchor["initialization_seed"]
                    and fit["test_labels_used_for_fit_or_checkpoint_selection"] == 0
                    and fit["test_graph_label_state"] == "zero_sentinel", "archived fit provenance differs")
        else:
            require(fit == anchor, "stage does not start from the frozen common model")
        auxiliary = receipt["auxiliary_fits"]
        expected_members = [(1, index == 0), (2, index == 0)] if method == "hybrid" and index < 3 else []
        require([(item["member"], item["reused"]) for item in auxiliary] == expected_members
                and all(item["train_ids_hash"] == ids_hash(l_ids)
                        and item["validation_ids_hash"] == validation_hash for item in auxiliary),
                "archived auxiliary members do not match the frozen K3 support")
        if live is not None:
            path = live / f"round_{index:02d}"
            digest(path / "round_receipt.json", hashes[index], "same-card round receipt")
            if index:
                _verify_fit(path, context, context_record["contract_hash"], labeled, truth, receipt)
                checkpoint = path / "model/best.pt"
        batch = receipt["outgoing_ids"]
        if index == len(rounds) - 1:
            require(not batch and receipt["acquisition_contract_hash"] is None,
                    "the Stage A terminal checkpoint must have no outgoing batch")
            break
        event = audit[index + 2]
        require(event["requested_rows"] == 32 and event["acquisitions_frozen"]
                and event["requested_ids_hash"] == ids_hash(batch), "reveal does not match sealed selection")
        if permutation is not None:
            require(batch == list(permutation[index * 32:(index + 1) * 32]),
                    "Random history is not the original frozen permutation")
        if live is not None:
            _verify_selection(path, receipt, context, labeled, pool, index)
        labeled, pool = _advance(context, labeled, pool, batch)
        if live is not None:
            revealed.extend(batch)
            store.freeze_acquisitions(revealed)
            truth = np.vstack((truth, store.reveal(batch, "after_acquisition_fit")))

    if live is not None:
        _bound_state("Stage A L429", checkpoint, fit["checkpoint_state_hash"])
    else:
        checkpoint = None
    return {"labeled": labeled, "pool": pool, "checkpoint": checkpoint, "fit": fit,
            "validation": receipt["validation"], "source_round_hash": stable_hash(receipt),
            "source_receipt_sha256": hashes[-1], "previous_rounds": rounds, "start_budget": 429}


def admit_trajectory(context, anchor_root, stage_a_root, method, gpu_uuid, packages):
    """Require live checkpoint and archived receipts before allowing a worker to fit."""
    require(stage_a_root is not None or method == "fixed_chemical32", "live Stage A root is required")
    return _replay(context, Path(anchor_root), Path(stage_a_root) if stage_a_root is not None else None,
                   method, gpu_uuid, packages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-root", type=Path, required=True)
    parser.add_argument("--stage-a-root", type=Path)
    parser.add_argument("--gpu-uuid", help="live UUID from nvidia-smi; required with --stage-a-root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.stage_a_root is not None and not args.gpu_uuid:
        parser.error("live admission requires --gpu-uuid")
    check_inputs()
    queue = _queue()
    rows = []
    with TemporaryDirectory(prefix="v3-admission-") as scratch:
        for seed in (SEEDS if args.seed is None else (args.seed,)):
            context = seq.SequentialSeedContext(seed, formal_partition(seed), Path(scratch) / str(seed), PREREG)
            role_evidence = {role: {"rows": len(indices), "ordered_ids_sha256": stable_hash(context.ids(indices))}
                             for role, indices in context.roles.items()}
            for method in (METHODS if args.method is None else (args.method,)):
                entry = {"method": method, "seed": seed, "roles": role_evidence}
                try:
                    result = _replay(context, args.anchor_root, args.stage_a_root, method,
                                     args.gpu_uuid or queue["gpu_uuid"],
                                     package_versions() if args.stage_a_root is not None else queue["packages"])
                    fit = result["fit"]
                    entry.update(status="ADMITTED" if result["checkpoint"] is not None else "RECEIPTS_ONLY",
                                 start_budget=result["start_budget"], source_receipt_sha256=result["source_receipt_sha256"],
                                 checkpoint_sha256=fit["checkpoint_sha256"], tensor_state_sha256=fit["checkpoint_state_hash"],
                                 ordered_l_sha256=stable_hash(context.ids(result["labeled"])),
                                 ordered_u_sha256=stable_hash(context.ids(result["pool"])),
                                 training_config_sha256=stable_hash(context.training_config()),
                                 target_scales=context.preprocessing["target_scales"],
                                 target_scale_fit_ids_hash=context.preprocessing["target_scale_fit_ids_hash"])
                except (OSError, RuntimeError, ValueError, KeyError) as error:
                    entry.update(status="BLOCKED", detail=str(error))
                rows.append(entry)
                print(json.dumps({key: entry.get(key) for key in ("seed", "method", "status", "detail")}), flush=True)
    atomic_json(args.output, {"mode": "live" if args.stage_a_root else "local_receipts_only", "rows": rows,
                             "expected_gpu_uuid": queue["gpu_uuid"], "new_main_fits": 0,
                             "new_auxiliary_fits": 0, "test_truth_access_count": 0})
    if any(entry["status"] == "BLOCKED" for entry in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
