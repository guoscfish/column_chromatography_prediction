"""Independently verify a sealed V3 cohort without fitting or reading original test truth."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, ids_hash, stable_hash
from src.qgeognn_al.active_learning_v2.sequential_acquisition import deterministic_random_permutation
from src.qgeognn_al.active_learning_v2.sequential_runner import _write_json_once
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.resources import SOURCE_DATA

from .admission import formal_partition, read_json, require
from .extension_contract import EXTENSION_BOUNDARY, EXTENSION_COMPLETION_NAME, EXTENSION_ROUND, EXTENSION_TARGET
from .extension_contract import verify_extension_authorization
from .run_v3 import BATCH_SIZE, FINAL_ROUNDS, FIRST_BUDGET, METHODS, PRIORITY_FOUR, SEEDS
from .run_v3 import expected_fits, starting_round


def checked_array(directory, receipt, name):
    filename = f"{name}.npy"
    path = directory / filename
    require(sha256_file(path) == receipt["files"][filename], f"array differs from its fit receipt: {path}")
    return np.load(path, allow_pickle=False)


def phase_completion(run_root, target, methods):
    if target == EXTENSION_TARGET:
        name, end = EXTENSION_COMPLETION_NAME, EXTENSION_ROUND
    else:
        name = "phase_1_completed.json" if target == 813 else (
            "phase_2_priority_four_completed.json" if methods == PRIORITY_FOUR else "phase_2_completed.json"
        )
        end = FINAL_ROUNDS[target]
    path = run_root / name
    require(path.is_file(), f"complete phase receipt is unavailable: {path}")
    receipt = read_json(path)
    expected = expected_fits(end, methods)
    cohorts = {f"{method}-{seed}" for method in methods for seed in SEEDS}
    require(receipt.get("target") == target and receipt.get("trajectories") == len(cohorts)
            and receipt.get("test_truth_access_count") == 0
            and all(receipt.get(key) == value for key, value in expected.items())
            and set(receipt.get("terminal_fit_receipts_sha256", {})) == cohorts,
            f"completion scope or ledger differs from the frozen cohort: {path}")
    return path, receipt


def verify_transition(directory, source, identity, fit_path, labeled, pool, ids, validation):
    """Check sealed selection/reveal provenance and reconstruct the next ordered state."""
    choice_path = directory / "selection_receipt.json"
    choice = read_json(choice_path)
    reveal = read_json(directory / "reveal_receipt.json")
    require(all(choice.get(k) == reveal.get(k) == v for k, v in identity.items()),
            f"selection or reveal identity mismatch: {directory}")
    picked = choice["outgoing_ids"]
    pool_index = dict(zip(ids[pool].tolist(), pool.tolist(), strict=True))
    require(len(picked) == len(set(picked)) == BATCH_SIZE and set(picked) <= pool_index.keys()
            and choice["fit_receipt_sha256"] == sha256_file(fit_path)
            and reveal["selection_receipt_sha256"] == sha256_file(choice_path)
            and stable_hash(picked) == reveal["selected_ids_ordered_hash"]
            == choice["acquisition_contract"]["selected_ids_ordered_hash"], f"illegal or unbound B32: {directory}")
    event = reveal["label_access"]
    require(event["purpose"] == "after_acquisition_fit" and event["roles"] == "u0"
            and event["acquisitions_frozen"] is True and event["requested_rows"] == BATCH_SIZE
            and event["requested_ids_hash"] == ids_hash(picked), f"invalid reveal support: {directory}")
    method, index = identity["method"], identity["round"]
    if method == "random":
        start = BATCH_SIZE * index
        require(picked == source["random_permutation"][start:start + BATCH_SIZE],
                f"selection is not the original Random slice: {directory}")
    expected_members = [1, 2] if method == "hybrid" else []
    auxiliary = choice["auxiliary_fits"]
    require([member["member"] for member in auxiliary] == expected_members
            and all(not member["reused"] and member["test_labels_used_for_fit_or_checkpoint_selection"] == 0
                    and member["train_ids_hash"] == ids_hash(ids[labeled])
                    and member["validation_ids_hash"] == ids_hash(ids[validation]) for member in auxiliary),
            f"unqualified auxiliary membership: {directory}")
    moved = np.asarray([pool_index[label] for label in picked], dtype=int)
    return np.r_[labeled, moved], pool[~np.isin(pool, moved)], len(auxiliary)


def verify_route(route, method, seed, end, ids, l0, u0, validation, truth):
    source = read_json(route / "source.json")
    start = starting_round(method)
    if method == "random":
        permutation = deterministic_random_permutation(ids[u0].tolist(), seed)
        require(source["random_permutation"] == list(permutation), f"initial Random permutation changed: {route}")
    count = Counter()
    expected_l, expected_u = None, None
    for index in range(start, end + 1):
        directory = route / f"round_{index:02d}"
        path = directory / "fit_receipt.json"
        fit = read_json(path)
        budget = FIRST_BUDGET + BATCH_SIZE * index
        identity = {"method": method, "seed": seed, "round": index, "active_labels": budget,
                    "test_truth_access_count": 0}
        require(all(fit.get(key) == value for key, value in identity.items())
                and fit["reused_stage_a"] is (index == start), f"fit identity mismatch: {directory}")
        require(fit["fit"].get("test_labels_used_for_fit_or_checkpoint_selection",
                               fit["fit"].get("test_truth_access_count")) == 0,
                f"fit provenance has unauthorized test usage: {directory}")
        labeled = checked_array(directory, fit, "labeled_indices")
        pool = checked_array(directory, fit, "unlabeled_indices")
        validation_rows = checked_array(directory, fit, "validation_indices")
        prediction = checked_array(directory, fit, "validation_predictions")
        if index == start:
            expected_l, expected_u = labeled, pool
            require(np.array_equal(labeled[:len(l0)], l0)
                    and np.array_equal(u0[~np.isin(u0, labeled[len(l0):])], pool)
                    and source["checkpoint_sha256"] == fit["fit"]["checkpoint_sha256"]
                    and source["source_receipt_sha256"] == fit["source_fit_receipt_sha256"]
                    and source["labeled_ids_hash"] == fit["labeled_ids_hash"]
                    and source["pool_ids_hash"] == fit["pool_ids_hash"], f"source checkpoint or support mismatches: {directory}")
            if method == "random":
                require(ids[labeled[len(l0):]].tolist() == list(permutation[:index * BATCH_SIZE]),
                        f"Random anchor has a different initial prefix: {directory}")
        require(np.array_equal(labeled, expected_l) and np.array_equal(pool, expected_u)
                and np.array_equal(np.sort(np.r_[labeled, pool]), np.sort(np.r_[l0, u0]))
                and np.array_equal(validation_rows, validation) and len(labeled) == budget,
                f"unexpected ordered support: {directory}")
        require(fit["labeled_ids_hash"] == stable_hash(ids[labeled].tolist())
                and fit["pool_ids_hash"] == stable_hash(ids[pool].tolist()), f"ordered support hash mismatch: {directory}")
        require(prediction.shape == (len(validation), 6), f"validation predictions do not align: {directory}")
        actual = point_metrics(truth, prediction, source["target_scales"])
        require(actual["all_outputs_finite"] and all(np.isclose(fit["validation"][name], value, atol=2e-7, rtol=0)
                                                     for name, value in actual.items()),
                f"development metrics differ from the validation prediction artifact: {directory}")
        count["main_fits"] += index > start
        count["round_states"] += 1
        if index == end:
            require(not any((directory / name).exists() for name in ("selection_receipt.json", "reveal_receipt.json")),
                    f"terminal state already has a later outgoing selection: {directory}")
            return count, sha256_file(path), actual["combined_normalized_rmse"]
        expected_l, expected_u, auxiliaries = verify_transition(directory, source, identity, path, labeled, pool, ids,
                                                               validation)
        count["auxiliary_fits"] += auxiliaries
        count["ordered_transitions"] += 1


def verify_extension_completion(run_root, completion, authorization_path):
    """Check the extension completion against its source and each committed A100 round."""
    authorization_sha = verify_extension_authorization(run_root, authorization_path)
    authorization = read_json(authorization_path)
    provenance = completion["parallel_seed_provenance"]
    plan_sha = provenance["plan_sha256"]
    routes = provenance["round_receipts_sha256"]
    assignments = authorization["shards"]
    evidence = {"extension_authorization_sha256": authorization_sha,
                **{f"new_{key}": value for key, value in authorization["additional_fits"].items()},
                "source_completion_sha256": authorization["source_completion_sha256"]}
    if "repartition" in provenance:
        from .repartition_control import verify_published_segments

        verify_published_segments(run_root, completion, authorization_path)
        return evidence
    require(
        completion["extension_authorization_sha256"] == authorization_sha
        and all(completion[f"new_{key}"] == value for key, value in authorization["additional_fits"].items())
        and provenance["boundary_labels"] == EXTENSION_BOUNDARY
        and read_json(run_root / "parallel" / f"active_{EXTENSION_TARGET}.json") == {"plan_sha256": plan_sha}
        and set(routes) == set(completion["terminal_fit_receipts_sha256"])
        and set(provenance["shards"]) == {row["name"] for row in assignments},
        "L1485 completion does not bind the authorized L1005 boundary and GPU shards",
    )
    first = FINAL_ROUNDS[EXTENSION_BOUNDARY] + 1
    numbers = range(first, EXTENSION_ROUND + 1)
    for assignment in assignments:
        shard = assignment["name"]
        directory = run_root / "parallel" / plan_sha / shard
        require(sha256_file(directory / "completed.json") == provenance["shards"][shard],
                f"L1485 shard completion bytes changed: {shard}")
        for seed in assignment["seeds"]:
            for method in METHODS:
                key = f"{method}-{seed}"
                trajectory = run_root / "rounds" / key
                require(set(routes[key]) == {str(n) for n in numbers}, f"L1485 round commits missing: {key}")
                for number in numbers:
                    path = directory / "round_receipts" / key / f"round_{number:02d}.json"
                    intent = directory / "intents" / key / path.name
                    source = trajectory / f"round_{number - 1:02d}"
                    fit = trajectory / f"round_{number:02d}" / "fit_receipt.json"
                    expected = {
                        "plan_sha256": plan_sha, "shard": shard, "gpu_uuid": assignment["gpu_uuid"],
                        "trajectory": key, "source_round": number - 1, "destination_round": number,
                        "target": EXTENSION_TARGET, "boundary_labels": EXTENSION_BOUNDARY,
                        "extension_authorization_sha256": authorization_sha, "test_truth_access_count": 0,
                        "intent_sha256": sha256_file(intent),
                        "source_fit_receipt_sha256": sha256_file(source / "fit_receipt.json"),
                        "selection_receipt_sha256": sha256_file(source / "selection_receipt.json"),
                        "reveal_receipt_sha256": sha256_file(source / "reveal_receipt.json"),
                        "fit_receipt_sha256": sha256_file(fit),
                    }
                    sidecar = read_json(path)
                    require(sha256_file(path) == routes[key][str(number)]
                            and all(sidecar.get(name) == value for name, value in expected.items()),
                            f"L1485 round commit differs from its sealed receipts: {path}")
    return evidence


def audit_phase(run_root, target, *, priority_four=False, extension_authorization=None):
    valid_targets = {*FINAL_ROUNDS, EXTENSION_TARGET}
    require(target in valid_targets and (target == 1005 or not priority_four), "unsupported phase scope")
    require((target == EXTENSION_TARGET) == (extension_authorization is not None),
            "L1485 integrity requires its extension authorization")
    methods = PRIORITY_FOUR if priority_four else METHODS
    end = EXTENSION_ROUND if target == EXTENSION_TARGET else FINAL_ROUNDS[target]
    completion_path, completion = phase_completion(run_root, target, methods)
    completion_sha = sha256_file(completion_path)
    extension = (verify_extension_completion(run_root, completion, extension_authorization)
                 if extension_authorization is not None else {})
    totals = Counter()
    terminal = {}
    metrics = []
    for seed in SEEDS:
        split = formal_partition(seed)
        ids = split.sample_id.astype(str).to_numpy()
        l0, u0, validation = (split.loc[split.role.eq(role), "canonical_index"].to_numpy(dtype=int)
                             for role in ("l0", "u0", "validation"))
        truth = RestrictedLabelStore(SOURCE_DATA, split).reveal(ids[validation].tolist(), "initial_fit")
        for method in methods:
            key = f"{method}-{seed}"
            count, terminal[key], score = verify_route(run_root / "rounds" / key, method, seed, end, ids,
                                                       l0, u0, validation, truth)
            totals.update(count)
            metrics.append({"method": method, "seed": seed, "combined_normalized_rmse": score})
    require(sha256_file(completion_path) == completion_sha
            and all(totals[key] == value for key, value in expected_fits(end, methods).items())
            and totals["ordered_transitions"] == totals["main_fits"]
            and terminal == completion["terminal_fit_receipts_sha256"],
            "independent verification differs from the sealed phase receipt")
    return {"status": "PASS", "target": target, **totals, "trajectories": len(terminal),
            "completion_sha256": completion_sha, "test_truth_access_count": 0,
            "terminal_metrics": metrics, **extension}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--target", type=int, choices=(*FINAL_ROUNDS, EXTENSION_TARGET), required=True)
    parser.add_argument("--priority-four", action="store_true")
    parser.add_argument("--extension-authorization", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.target != 1005 and args.priority_four:
        parser.error("the four-method option applies only at L1005")
    with threadpool_limits(limits=2):
        report = audit_phase(args.run_root, args.target, priority_four=args.priority_four,
                             extension_authorization=args.extension_authorization)
    _write_json_once(args.output, report)


if __name__ == "__main__":
    main()
