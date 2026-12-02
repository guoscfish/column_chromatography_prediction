"""Seal replacement-GPU seed ownership and aggregate two verified V3 shards."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
from math import isfinite, isclose
from pathlib import Path
from statistics import mean

from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore
from src.qgeognn_al.active_learning_v2.sequential_runner import _write_json_once
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA

from ..numerical_al_v2_20261127 import cuda_hardware_parity as parity_rules
from .admission import formal_partition, gpu_key, read_json, require
from .extension_contract import EXTENSION_BOUNDARY, EXTENSION_COMPLETION_NAME, EXTENSION_ROUND, EXTENSION_TARGET
from .extension_contract import verify_extension_authorization
from .phase_integrity import verify_route
from .qualify_second_a100 import SECOND_A100
from .run_v3 import BATCH_SIZE, CONFIG, FINAL_ROUNDS, FIRST_BUDGET, METHODS, SEEDS
from .run_v3 import expected_fits, phase_one_gate


BOUNDARIES = {749, 781, 813, EXTENSION_BOUNDARY}
TARGET_ROUNDS = {**FINAL_ROUNDS, EXTENSION_TARGET: EXTENSION_ROUND}


@contextmanager
def idle_writer(root):
    """Exclude legacy and shard workers during a plan or global terminal commit."""
    with (root / ".worker.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("the V3 trajectory writer is active; wait for the agreed cut") from error
        yield


def round_number(labels):
    return (labels - FIRST_BUDGET) // BATCH_SIZE


def route_keys(seeds):
    return {f"{method}-{seed}" for seed in seeds for method in METHODS}


def fit_at(root, route, labels):
    index = round_number(labels)
    return root / "rounds" / route / f"round_{index:02d}" / "fit_receipt.json"


def verify_fit_at(root, route, labels):
    method, seed = route.rsplit("-", 1)
    path = fit_at(root, route, labels)
    record = read_json(path)
    require(
        (record["method"], record["seed"], record["round"], record["active_labels"],
         record["test_truth_access_count"], record["reused_stage_a"])
        == (method, int(seed), round_number(labels), labels, 0, False)
        and record["fit"]["test_labels_used_for_fit_or_checkpoint_selection"] == 0
        and record["validation"]["all_outputs_finite"] is True,
        f"invalid boundary fit receipt: {path}",
    )
    expected = record["fit"]["checkpoint_sha256"]
    require(record["files"]["model/best.pt"] == expected
            and sha256_file(path.parent / "model/best.pt") == expected, f"checkpoint bytes changed: {path}")
    return path


def qualified_devices(root, evidence_path):
    queue_file = root / "queue_contract.json"
    queue = read_json(queue_file)
    evidence = read_json(evidence_path)
    config = read_json(CONFIG)
    frozen = sha256_file(CONFIG)
    require(
        queue["frozen_config_sha256"] == frozen and queue["test_truth_access_count"] == 0
        and queue["gpu_model"] == config["cuda"]["preferred_model"]
        and gpu_key(queue["gpu_uuid"]) == gpu_key(config["cuda"]["preferred_uuid"])
        and evidence["source_queue_sha256"] == sha256_file(queue_file)
        and evidence["v3_config_sha256"] == frozen
        and evidence["config_sha256"] == parity_rules.CONFIG_SHA256 == sha256_file(parity_rules.CONFIG_FILE)
        and gpu_key(evidence["original_gpu_uuid"]) == gpu_key(queue["gpu_uuid"])
        and gpu_key(evidence["gpu_uuid"]) == gpu_key(SECOND_A100)
        and evidence["gpu"] == queue["gpu_model"] and evidence["packages"] == queue["packages"]
        and evidence["device_capability"] == [8, 0]
        and evidence["deterministic_algorithms"] is True
        and evidence["status"] == "PASS" and evidence["budget"] == 685
        and evidence["seeds"] == evidence["passed_seeds"] == list(SEEDS)
        and evidence["parity_refits"] == len(SEEDS)
        and evidence["newly_revealed_candidate_labels"] == evidence["test_truth_access_count"] == 0,
        "42002 does not have a passing hardware qualification bound to this original V3 queue",
    )
    directory = evidence_path.parent
    require(sha256_file(directory / "reference_inputs.json") == evidence["reference_inputs_sha256"]
            and set(evidence["per_seed_receipts"]) == {str(seed) for seed in SEEDS},
            "qualification reference or seed scope changed")
    settings = read_json(parity_rules.CONFIG_FILE)
    differences = []
    for seed in SEEDS:
        item_path = directory / f"seed_{seed}" / "seed_parity.json"
        row = read_json(item_path)
        archived = verify_fit_at(root, f"random-{seed}", 685)
        source = row["source"]
        require(
            sha256_file(item_path) == evidence["per_seed_receipts"][str(seed)]
            and row["seed"] == source["seed"] == seed and row["seed_pass"] is True
            and row["test_truth_access_count"] == row["newly_revealed_candidate_labels"] == 0
            and source["method"] == "random" and source["budget"] == 685
            and source["round_receipts"][str(round_number(685))]["fit_receipt_sha256"] == sha256_file(archived)
            and source["checkpoint_sha256"] == read_json(archived)["fit"]["checkpoint_sha256"],
            f"qualification seed {seed} is not bound to the sealed Random L685 reference",
        )
        for mode in ("fixed_checkpoint", "refit"):
            gate = parity_rules.metric_gate(row[f"{mode}_delta"], settings, mode)
            require(all(gate.values()) and row[f"{mode}_gate"] == gate, f"failed {mode} parity on seed {seed}")
        history = row["refit_checkpoint_history_combined_abs_delta"]
        require(row["own_history_gate"] is True
                and 0 <= history <= settings["refit_checkpoint_to_its_own_history_max_combined_nrmse_delta"],
                f"qualification seed {seed} did not reproduce its refit checkpoint")
        differences.append(abs(row["refit_delta"]["combined_normalized_rmse"]))
    actual = mean(differences)
    require(isfinite(actual)
            and actual <= settings["refit_mean_absolute_combined_nrmse_delta"]
            and isclose(actual, evidence["mean_absolute_combined_nrmse_delta"], rel_tol=0.0, abs_tol=1e-15),
            "five-seed mean absolute refit drift is missing or exceeds its frozen gate")
    return queue["gpu_uuid"], evidence["gpu_uuid"]


def clean_boundary(root, boundary):
    """Refuse retroactive GPU assignment once any outgoing batch or fitted state exists."""
    for route in sorted(route_keys(SEEDS)):
        terminal = fit_at(root, route, boundary)
        require(all(not (terminal.parent / name).exists() for name in
                    ("selection_receipt.json", "reveal_receipt.json", "acquisition_artifacts")),
                f"outgoing acquisition work already exists at the proposed cut: {terminal.parent}")
        later = [path for path in terminal.parent.parent.glob("round_*")
                 if path.name > terminal.parent.name]
        require(not later, f"an existing later round prevents a clean cut: {later}")


def plan_contents(root, evidence, boundary, target, review, extension_authorization=None):
    require((boundary, target) in ((749, 813), (781, 813), (813, 1005), (EXTENSION_BOUNDARY, EXTENSION_TARGET)),
            "unsupported same-card cut or target budget")
    require((target == EXTENSION_TARGET) == (extension_authorization is not None),
            "L1485 requires the explicit extension authorization")
    if target == 1005:
        review_hash = phase_one_gate(root, review)
    else:
        require(review is None, "only an L1005 plan takes an L813 review")
        review_hash = None
    original, replacement = qualified_devices(root, evidence)
    plan = {
        "schema_version": 1, "target": target, "boundary_labels": boundary,
        "frozen_config_sha256": sha256_file(CONFIG),
        "source_queue_sha256": sha256_file(root / "queue_contract.json"),
        "boundary_fit_receipts_sha256": {route: sha256_file(verify_fit_at(root, route, boundary))
                                        for route in sorted(route_keys(SEEDS))},
        "parity_receipt_sha256": sha256_file(evidence),
        "phase_1_review_sha256": review_hash,
        "shards": [{"name": "original", "gpu_uuid": original, "seeds": list(SEEDS[:3])},
                   {"name": "replacement", "gpu_uuid": replacement, "seeds": list(SEEDS[3:])}],
    }
    if extension_authorization is not None:
        plan["extension_authorization_sha256"] = verify_extension_authorization(root, extension_authorization)
        require(plan["shards"] == read_json(extension_authorization)["shards"],
                "the extension must keep the sealed L1005 method and GPU seed assignment")
    return plan


def build_plan(root, output, evidence, boundary, target, review=None, extension_authorization=None):
    with idle_writer(root):
        directory = root / "parallel"
        directory.mkdir(exist_ok=True)
        with (directory / ".plan.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            plan = plan_contents(root, evidence, boundary, target, review, extension_authorization)
            active = directory / f"active_{target}.json"
            if active.is_file():
                require(output.is_file() and read_json(active) == {"plan_sha256": sha256_file(output)}
                        and read_json(output) == plan, "a different immutable plan already owns this target")
            else:
                clean_boundary(root, boundary)
                output.parent.mkdir(parents=True, exist_ok=True)
                _write_json_once(output, plan)
                _write_json_once(active, {"plan_sha256": sha256_file(output)})
            return sha256_file(output)


def verify_round_provenance(root, directory, route, number, declaration):
    name = f"round_{number:02d}.json"
    intent_path = directory / "intents" / route / name
    intent = read_json(intent_path)
    receipt_path = directory / "round_receipts" / route / name
    receipt = read_json(receipt_path)
    source = fit_at(root, route, FIRST_BUDGET + (number - 1) * BATCH_SIZE)
    destination = fit_at(root, route, FIRST_BUDGET + number * BATCH_SIZE)
    expected_intent = {
        **declaration, "trajectory": route, "source_round": number - 1, "destination_round": number,
        "source_fit_receipt_sha256": sha256_file(source),
    }
    require(all(intent.get(key) == value for key, value in expected_intent.items()),
            f"round intent changed or is assigned to a different physical GPU: {intent_path}")
    expected = {
        **expected_intent, "intent_sha256": sha256_file(intent_path), "fit_receipt_sha256": sha256_file(destination),
        "selection_receipt_sha256": sha256_file(source.parent / "selection_receipt.json"),
        "reveal_receipt_sha256": sha256_file(source.parent / "reveal_receipt.json"), "test_truth_access_count": 0,
    }
    require(all(receipt.get(key) == value for key, value in expected.items()),
            f"cross-GPU round receipt does not match the sealed fit and acquisition: {receipt_path}")
    return sha256_file(receipt_path)


def audit_science(root, target, terminals):
    end = TARGET_ROUNDS[target]
    with threadpool_limits(limits=2):
        found = {}
        total = {"main_fits": 0, "auxiliary_fits": 0}
        for seed in SEEDS:
            split = formal_partition(seed)
            ids = split.sample_id.astype(str).to_numpy()
            l0, u0, validation = (split.loc[split.role.eq(role), "canonical_index"].to_numpy(dtype=int)
                                  for role in ("l0", "u0", "validation"))
            truth = RestrictedLabelStore(SOURCE_DATA, split).reveal(ids[validation].tolist(), "initial_fit")
            for method in METHODS:
                route = f"{method}-{seed}"
                counts, found[route], _ = verify_route(root / "rounds" / route, method, seed, end,
                                                       ids, l0, u0, validation, truth)
                for name in total:
                    total[name] += counts[name]
    require(found == terminals and total == expected_fits(end),
            "the separate ordered-support and validation replay does not match the shard results")


def aggregate(root, plan_path, evidence, review=None, extension_authorization=None):
    with idle_writer(root):
        plan = read_json(plan_path)
        target, boundary = plan["target"], plan["boundary_labels"]
        plan_sha = sha256_file(plan_path)
        require(plan == plan_contents(root, evidence, boundary, target, review, extension_authorization)
                and read_json(root / "parallel" / f"active_{target}.json") == {"plan_sha256": plan_sha},
                "the shard plan, qualification receipt, boundary inputs or active pin differ")
        end = TARGET_ROUNDS[target]
        span = range(round_number(boundary) + 1, end + 1)
        parallel = root / "parallel" / plan_sha
        terminals, rounds, shard_digests = {}, {}, {}
        name = {813: "phase_1_completed.json", 1005: "phase_2_completed.json",
                EXTENSION_TARGET: EXTENSION_COMPLETION_NAME}[target]
        output = root / name
        previous = read_json(output).get("parallel_seed_provenance") if output.is_file() else None
        worker_hash = sha256_file(Path(__file__).with_name("parallel_seed_worker.py"))
        for assignment in plan["shards"]:
            key = assignment["name"]
            seeds = assignment["seeds"]
            directory = parallel / key
            completion = directory / "completed.json"
            sealed = read_json(completion)
            completion_hash = sha256_file(completion)
            # A previously published completion already pins the historical worker declaration.
            expected_worker = (sealed["worker_source_sha256"]
                               if previous and previous["shards"].get(key) == completion_hash else worker_hash)
            declaration = {
                "plan_sha256": plan_sha, "shard": key, "gpu_uuid": assignment["gpu_uuid"],
                "target": target, "boundary_labels": boundary, "seeds": seeds,
                "worker_source_sha256": expected_worker, "parity_receipt_sha256": plan["parity_receipt_sha256"],
            }
            if extension_authorization is not None:
                declaration["extension_authorization_sha256"] = plan["extension_authorization_sha256"]
            routes = route_keys(seeds)
            scale = len(seeds)
            whole_cohort = expected_fits(end)
            require(
                all(sealed.get(field) == value for field, value in declaration.items())
                and sealed["test_truth_access_count"] == 0 and sealed["trajectories"] == len(routes)
                and sealed["main_fits"] == whole_cohort["main_fits"] // len(SEEDS) * scale
                and sealed["auxiliary_fits"] == whole_cohort["auxiliary_fits"] // len(SEEDS) * scale
                and sealed["new_main_fits"] == len(span) * len(routes)
                and sealed["new_auxiliary_fits"] == len(span) * scale * 2
                and set(sealed["terminal_fit_receipts_sha256"]) == routes,
                f"unexpected cumulative or new scientific fit counts in {completion}",
            )
            for route in sorted(routes):
                terminal = verify_fit_at(root, route, target)
                result = sha256_file(terminal)
                require(result == sealed["terminal_fit_receipts_sha256"][route],
                        f"terminal fit receipt differs from its shard seal: {route}")
                terminals[route] = result
                rounds[route] = {str(number): verify_round_provenance(root, directory, route, number, declaration)
                                 for number in span}
            shard_digests[key] = completion_hash
        require(set(terminals) == route_keys(SEEDS), "not all thirty unique trajectories completed")
        audit_science(root, target, terminals)
        record = {
            **expected_fits(end), "target": target, "trajectories": len(terminals),
            "terminal_fit_receipts_sha256": terminals, "test_truth_access_count": 0,
            "parallel_seed_provenance": {"plan_sha256": plan_sha, "boundary_labels": boundary,
                                        "shards": shard_digests, "round_receipts_sha256": rounds},
        }
        if extension_authorization is not None:
            previous_cohort = expected_fits(FINAL_ROUNDS[EXTENSION_BOUNDARY])
            record.update(
                extension_authorization_sha256=plan["extension_authorization_sha256"],
                new_main_fits=record["main_fits"] - previous_cohort["main_fits"],
                new_auxiliary_fits=record["auxiliary_fits"] - previous_cohort["auxiliary_fits"],
            )
        _write_json_once(output, record)
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "aggregate"):
        command = commands.add_parser(name)
        command.add_argument("--run-root", type=Path, required=True)
        command.add_argument("--parity", type=Path, required=True)
        command.add_argument("--phase-one-review", type=Path)
        command.add_argument("--extension-authorization", type=Path)
        if name == "plan":
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--boundary", type=int, required=True, choices=sorted(BOUNDARIES))
            command.add_argument("--target", type=int, required=True, choices=sorted(TARGET_ROUNDS))
        else:
            command.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        print(build_plan(args.run_root, args.output, args.parity, args.boundary, args.target, args.phase_one_review,
                         args.extension_authorization))
    else:
        print(aggregate(args.run_root, args.plan, args.parity, args.phase_one_review, args.extension_authorization))


if __name__ == "__main__":
    main()
