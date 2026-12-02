"""Append a clean, audited GPU reassignment to the existing L1485 plan."""

from __future__ import annotations

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from src.qgeognn_al.active_learning_v2.sequential_runner import _write_json_once
from src.qgeognn_al.artifacts import sha256_file

from ..numerical_al_v2_20261127 import cuda_hardware_parity as gates
from .admission import gpu_key, read_json, require
from .extension_contract import EXTENSION_BOUNDARY, EXTENSION_COMPLETION_NAME, EXTENSION_ROUND, EXTENSION_TARGET
from .extension_contract import verify_extension_authorization
from .parallel_seed_control import audit_science, fit_at, idle_writer, plan_contents, round_number, route_keys
from .parallel_seed_control import verify_fit_at, verify_round_provenance
from .qualify_third_a100 import SHARED_PROGRAM_SHA256, THIRD_A100
from .run_v3 import BATCH_SIZE, CONFIG, FIRST_BUDGET, SEEDS, expected_fits


NAMES = ("original_157", "replacement_887", "third_2357")
OLD_SHARDS = ("original", "replacement")
QUALIFICATION_NAME = "hardware_parity.json"


def copy_exact(source, target):
    source_bytes = source.read_bytes()
    if target.exists():
        require(target.read_bytes() == source_bytes, f"refusing to replace sealed artifact: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(target.suffix + ".tmp")
    pending.write_bytes(source_bytes)
    pending.replace(target)


def encoded_hash(record):
    return sha256((json.dumps(record, indent=2) + "\n").encode()).hexdigest()


def plan_root(root, digest=None):
    directory = root / "parallel" / "repartition"
    return directory / digest if digest is not None else directory


def active_assignment(root):
    return plan_root(root) / f"active_{EXTENSION_TARGET}.json"


def validate_parent(root, parent_path, authorization, second_parity):
    parent = read_json(parent_path)
    parent_sha = sha256_file(parent_path)
    require(
        parent == plan_contents(root, second_parity, EXTENSION_BOUNDARY, EXTENSION_TARGET, None, authorization)
        and read_json(root / "parallel" / f"active_{EXTENSION_TARGET}.json") == {"plan_sha256": parent_sha},
        "the original L1485 plan is not the immutable active parent",
    )
    return parent, parent_sha


def qualify_third(root, path, original_uuid, replacement_uuid):
    """Replay the frozen numerical parity thresholds from the third card receipts."""
    proof = read_json(path)
    queue_file = root / "queue_contract.json"
    queue = read_json(queue_file)
    uuid = proof["gpu_uuid"]
    require(gpu_key(uuid) == gpu_key(THIRD_A100)
            and gpu_key(uuid) not in {gpu_key(original_uuid), gpu_key(replacement_uuid)}
            and gpu_key(proof["original_gpu_uuid"]) == gpu_key(original_uuid)
            and proof["source_queue_sha256"] == sha256_file(queue_file)
            and proof["v3_config_sha256"] == sha256_file(CONFIG)
            and proof["config_sha256"] == gates.CONFIG_SHA256 == sha256_file(gates.CONFIG_FILE)
            and proof["program_sha256"] == sha256_file(Path(__file__).with_name("qualify_third_a100.py"))
            and proof["shared_program_sha256"] == SHARED_PROGRAM_SHA256
            and proof["status"] == "PASS"
            and proof["packages"] == queue["packages"] and proof["gpu"] == queue["gpu_model"]
            and proof["device_capability"] == [8, 0] and proof["deterministic_algorithms"] is True
            and proof["seeds"] == proof["passed_seeds"] == list(SEEDS)
            and proof["parity_refits"] == len(SEEDS)
            and proof["newly_revealed_candidate_labels"] == proof["test_truth_access_count"] == proof["formal_main_fits"] == 0,
            "third A100 qualification is missing, failed or bound to a different frozen run")
    references = path.parent / "reference_inputs.json"
    reference = read_json(references)
    require(sha256_file(references) == proof["reference_inputs_sha256"]
            and reference["source_queue_sha256"] == proof["source_queue_sha256"]
            and [entry["seed"] for entry in reference["plans"]] == list(SEEDS)
            and set(proof["per_seed_receipts"]) == {str(seed) for seed in SEEDS},
            "third A100 reference or per-seed qualification roster changed")
    settings = read_json(gates.CONFIG_FILE)
    differences = []
    budget = proof["budget"]
    require(budget == 685, "third A100 qualification uses a different frozen L685 reference")
    for source in reference["plans"]:
        seed = source["seed"]
        evidence = path.parent / f"seed_{seed}" / "seed_parity.json"
        row = read_json(evidence)
        checkpoint = verify_fit_at(root, f"random-{seed}", budget)
        require(sha256_file(evidence) == proof["per_seed_receipts"][str(seed)]
                and row["seed"] == seed and row["source"] == source
                and row["seed_pass"] is True and row["own_history_gate"] is True
                and row["newly_revealed_candidate_labels"] == row["test_truth_access_count"] == 0
                and source["method"] == "random" and source["budget"] == budget
                and source["round_receipts"][str(round_number(budget))]["fit_receipt_sha256"] == sha256_file(checkpoint)
                and source["checkpoint_sha256"] == read_json(checkpoint)["fit"]["checkpoint_sha256"]
                and 0 <= row["refit_checkpoint_history_combined_abs_delta"]
                <= settings["refit_checkpoint_to_its_own_history_max_combined_nrmse_delta"],
                f"third A100 seed {seed} proof does not bind the registered checkpoint")
        for mode in ("fixed_checkpoint", "refit"):
            checked = gates.metric_gate(row[f"{mode}_delta"], settings, mode)
            require(all(checked.values()) and row[f"{mode}_gate"] == checked,
                    f"third A100 {mode} drift exceeds the original gates for seed {seed}")
        differences.append(abs(row["refit_delta"]["combined_normalized_rmse"]))
    actual = mean(differences)
    require(actual == proof["mean_absolute_combined_nrmse_delta"]
            and actual <= settings["refit_mean_absolute_combined_nrmse_delta"],
            "third A100 mean absolute refit drift exceeds the original gate")
    return uuid


def verify_third_device(root, third_parity):
    from .qualify_second_a100 import SECOND_A100

    original = read_json(root / "queue_contract.json")["gpu_uuid"]
    return qualify_third(root, third_parity, original, SECOND_A100)


def parent_declaration(root, parent, parent_sha, name):
    assignment = next(shard for shard in parent["shards"] if shard["name"] == name)
    directory = root / "parallel" / parent_sha / name
    worker = directory / "worker_contract.json"
    declaration = read_json(worker)
    require(declaration == {
        "plan_sha256": parent_sha, "shard": name, "gpu_uuid": assignment["gpu_uuid"],
        "target": EXTENSION_TARGET, "boundary_labels": EXTENSION_BOUNDARY, "seeds": assignment["seeds"],
        "worker_source_sha256": sha256_file(Path(__file__).with_name("parallel_seed_worker.py")),
        "parity_receipt_sha256": parent["parity_receipt_sha256"],
        "extension_authorization_sha256": parent["extension_authorization_sha256"],
    }, f"the original {name} worker declaration differs from the pinned parent")
    return assignment, directory, declaration


def check_completion(root, directory, declaration, begin):
    path = directory / "completed.json"
    receipt = read_json(path)
    routes = route_keys(declaration["seeds"])
    end = EXTENSION_ROUND
    counts = expected_fits(end)
    seeds = len(declaration["seeds"])
    require(
        all(receipt.get(key) == value for key, value in declaration.items())
        and receipt["trajectories"] == len(routes) and receipt["test_truth_access_count"] == 0
        and receipt["main_fits"] == counts["main_fits"] // len(SEEDS) * seeds
        and receipt["auxiliary_fits"] == counts["auxiliary_fits"] // len(SEEDS) * seeds
        and receipt["new_main_fits"] == len(routes) * (end - begin)
        and receipt["new_auxiliary_fits"] == 2 * seeds * (end - begin)
        and set(receipt["terminal_fit_receipts_sha256"]) == routes,
        f"invalid completed shard scope or fit count: {path}")
    terminals = {}
    for route in sorted(routes):
        terminal = verify_fit_at(root, route, EXTENSION_TARGET)
        terminals[route] = sha256_file(terminal)
        require(terminals[route] == receipt["terminal_fit_receipts_sha256"][route]
                and not any((terminal.parent / name).exists() for name in ("selection_receipt.json", "reveal_receipt.json")),
                f"L1485 terminal changed or has outgoing work: {route}")
    receipts = {
        route: {str(index): verify_round_provenance(root, directory, route, index, declaration)
                for index in range(begin + 1, end + 1)}
        for route in sorted(routes)
    }
    return sha256_file(path), terminals, receipts


def proposed_assignments(parent, third_uuid, third_parity_sha):
    original, replacement = parent["shards"]
    require((original["name"], replacement["name"]) == OLD_SHARDS
            and original["seeds"] == list(SEEDS[:3]) and replacement["seeds"] == list(SEEDS[3:]),
            "parent GPU and seed assignments differ from the authorized roster")
    return [
        {"name": name, "gpu_uuid": uuid, "seeds": [seed], "qualification_sha256": proof}
        for name, uuid, seed, proof in zip(
            NAMES, (original["gpu_uuid"], replacement["gpu_uuid"], third_uuid),
            SEEDS[:3], (parent["parity_receipt_sha256"], parent["parity_receipt_sha256"], third_parity_sha), strict=True,
        )
    ]


def source_transfers(root, parent, parent_sha, assignments, boundary, *, clean=False):
    original, directory, declaration = parent_declaration(root, parent, parent_sha, "original")
    first, cut = round_number(EXTENSION_BOUNDARY), round_number(boundary)
    require(boundary == FIRST_BUDGET + cut * BATCH_SIZE and first < cut < EXTENSION_ROUND,
            "repartition requires a common sealed boundary before L1485")
    require(not (directory / "completed.json").exists(), "the original shard has already completed L1485")
    records = {}
    for assignment in assignments:
        seed, = assignment["seeds"]
        routes = sorted(route_keys((seed,)))
        checkpoints, receipts = {}, {}
        for route in routes:
            fit = verify_fit_at(root, route, boundary)
            checkpoints[route] = sha256_file(fit)
            receipts[route] = {
                str(number): verify_round_provenance(root, directory, route, number, declaration)
                for number in range(first + 1, cut + 1)
            }
            require(not any((directory / "round_receipts" / route / f"round_{number:02d}.json").exists()
                            for number in range(cut + 1, EXTENSION_ROUND + 1)),
                    f"original work is sealed beyond the repartition cut: {route}")
            if clean:
                require(not any((fit.parent / name).exists() for name in
                                ("selection_receipt.json", "reveal_receipt.json", "acquisition_artifacts"))
                        and not any(next_round.name > fit.parent.name
                                    for next_round in fit.parent.parent.glob("round_*")),
                        f"outgoing selection or work already exists at the repartition cut: {route}")
        records[seed] = {
            "schema_version": 1, "seed": seed, "target": EXTENSION_TARGET, "boundary_labels": boundary,
            "parent_plan_sha256": parent_sha, "extension_authorization_sha256": parent["extension_authorization_sha256"],
            "source_shard": original["name"], "source_gpu_uuid": original["gpu_uuid"],
            "destination_shard": assignment["name"], "destination_gpu_uuid": assignment["gpu_uuid"],
            "qualification_sha256": assignment["qualification_sha256"], "test_truth_access_count": 0,
            "source_fit_receipts_sha256": checkpoints, "prior_round_receipts_sha256": receipts,
        }
    return records


def derive_plan(root, parent_path, authorization, second_parity, third_parity, boundary, *, clean=False):
    parent, parent_sha = validate_parent(root, parent_path, authorization, second_parity)
    finished_assignment, finished_dir, finished_declaration = parent_declaration(root, parent, parent_sha, "replacement")
    finished, _, _ = check_completion(root, finished_dir, finished_declaration, round_number(EXTENSION_BOUNDARY))
    third_uuid = qualify_third(root, third_parity, parent["shards"][0]["gpu_uuid"], finished_assignment["gpu_uuid"])
    assignments = proposed_assignments(parent, third_uuid, sha256_file(third_parity))
    transfers = source_transfers(root, parent, parent_sha, assignments, boundary, clean=clean)
    plan = {
        "schema_version": 1, "target": EXTENSION_TARGET, "boundary_labels": boundary,
        "parent_plan_sha256": parent_sha, "extension_authorization_sha256": parent["extension_authorization_sha256"],
        "source_queue_sha256": parent["source_queue_sha256"], "frozen_config_sha256": parent["frozen_config_sha256"],
        "boundary_fit_receipts_sha256": {route: digest for rec in transfers.values()
                                        for route, digest in rec["source_fit_receipts_sha256"].items()},
        "finished_replacement_sha256": finished,
        "transfer_records_sha256": {str(seed): encoded_hash(value) for seed, value in transfers.items()},
        "shards": assignments,
    }
    return plan, transfers


def persist_qualification(evidence, folder):
    copy_exact(evidence, folder / QUALIFICATION_NAME)
    copy_exact(evidence.parent / "reference_inputs.json", folder / "reference_inputs.json")
    for seed in SEEDS:
        relative = Path(f"seed_{seed}/seed_parity.json")
        copy_exact(evidence.parent / relative, folder / relative)


def publish_plan(root, output, parent, authorization, second_parity, third_parity, boundary):
    with idle_writer(root):
        directory = plan_root(root)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".plan.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            active = active_assignment(root)
            if active.exists():
                return verify_published_plan(root, output, parent, authorization, second_parity, third_parity)[1]
            require(not (root / EXTENSION_COMPLETION_NAME).exists(), "L1485 already has a completion receipt")
            plan, transfers = derive_plan(root, parent, authorization, second_parity, third_parity, boundary, clean=True)
            digest = encoded_hash(plan)
            folder = plan_root(root, digest)
            _write_json_once(folder / "plan.json", plan)
            require(sha256_file(folder / "plan.json") == digest, "serialized repartition plan differs from its digest")
            copy_exact(parent, folder / "parent_plan.json")
            copy_exact(authorization, folder / "extension_authorization.json")
            persist_qualification(second_parity, folder / "second_qualification")
            persist_qualification(third_parity, folder / "third_qualification")
            for seed, record in transfers.items():
                path = folder / "transfers" / f"seed_{seed}.json"
                _write_json_once(path, record)
                require(sha256_file(path) == plan["transfer_records_sha256"][str(seed)],
                        f"serialized transfer differs from the plan: {seed}")
            copy_exact(folder / "plan.json", output)
            _write_json_once(active, {"plan_sha256": digest})
            return digest


def verify_published_plan(root, plan_path, parent_plan, authorization, second_parity, third_parity):
    """Check publication and immutable ownership inputs without requiring an idle or clean run."""
    plan = read_json(plan_path)
    digest = sha256_file(plan_path)
    folder = plan_root(root, digest)
    authorized = verify_extension_authorization(root, authorization)
    require(
        read_json(active_assignment(root)) == {"plan_sha256": digest}
        and sha256_file(folder / "plan.json") == digest
        and sha256_file(folder / "parent_plan.json") == sha256_file(parent_plan) == plan["parent_plan_sha256"]
        and sha256_file(folder / "extension_authorization.json") == authorized == plan["extension_authorization_sha256"]
        and sha256_file(root / "queue_contract.json") == plan["source_queue_sha256"]
        and sha256_file(CONFIG) == plan["frozen_config_sha256"],
        "repartition plan or its original L1485 ownership binding changed")
    parent = read_json(parent_plan)
    require(read_json(root / "parallel" / f"active_{EXTENSION_TARGET}.json") == {
                "plan_sha256": plan["parent_plan_sha256"]}
            and sha256_file(folder / "second_qualification" / QUALIFICATION_NAME) == sha256_file(second_parity)
            == parent["parity_receipt_sha256"]
            and sha256_file(folder / "third_qualification" / QUALIFICATION_NAME) == sha256_file(third_parity)
            and plan["shards"] == proposed_assignments(parent, read_json(third_parity)["gpu_uuid"],
                                                       sha256_file(third_parity))
            and plan["schema_version"] == 1 and plan["target"] == EXTENSION_TARGET,
            "the qualified source GPU, parent plan or replacement seed assignments changed")
    for key, expected in plan["boundary_fit_receipts_sha256"].items():
        require(sha256_file(fit_at(root, key, plan["boundary_labels"])) == expected, f"sealed transfer fit changed: {key}")
    for seed in SEEDS[:3]:
        path = folder / "transfers" / f"seed_{seed}.json"
        require(sha256_file(path) == plan["transfer_records_sha256"][str(seed)],
                f"sealed transfer record changed: {seed}")
    return plan, digest


def final_record(root, plan_path, parent_path, authorization, second_parity, third_parity):
    plan, digest = verify_published_plan(root, plan_path, parent_path, authorization, second_parity, third_parity)
    derived, transfers = derive_plan(root, parent_path, authorization, second_parity, third_parity, plan["boundary_labels"])
    require(plan == derived, "recomputed repartition transfer evidence differs from the sealed plan")
    parent = read_json(parent_path)
    _, old_dir, old_declaration = parent_declaration(root, parent, plan["parent_plan_sha256"], "replacement")
    old_digest, terminals, rounds = check_completion(root, old_dir, old_declaration, round_number(EXTENSION_BOUNDARY))
    all_shard_digests = {}
    folder = plan_root(root, digest)
    worker_hash = sha256_file(Path(__file__).with_name("repartition_l1485_worker.py"))
    for assignment in plan["shards"]:
        name = assignment["name"]
        declaration = {
            "plan_sha256": digest, "parent_plan_sha256": plan["parent_plan_sha256"], "shard": name,
            "gpu_uuid": assignment["gpu_uuid"], "target": EXTENSION_TARGET, "boundary_labels": plan["boundary_labels"],
            "seeds": assignment["seeds"], "worker_source_sha256": worker_hash,
            "parity_receipt_sha256": assignment["qualification_sha256"],
            "extension_authorization_sha256": plan["extension_authorization_sha256"],
        }
        child = folder / name
        require(read_json(child / "worker_contract.json") == declaration, f"segment worker declaration differs: {name}")
        shard_sha, seen_terminals, seen_rounds = check_completion(root, child, declaration, round_number(plan["boundary_labels"]))
        require(not set(seen_terminals) & set(terminals), f"duplicate completed trajectory in {name}")
        terminals.update(seen_terminals)
        seed, = assignment["seeds"]
        transfer = transfers[seed]
        for route, suffix in seen_rounds.items():
            prefix = transfer["prior_round_receipts_sha256"][route]
            require(not set(prefix) & set(suffix), f"overlapping GPU provenance for {route}")
            rounds[route] = {**prefix, **suffix}
        all_shard_digests[name] = shard_sha
    expected_rounds = {str(index) for index in range(round_number(EXTENSION_BOUNDARY) + 1, EXTENSION_ROUND + 1)}
    require(set(terminals) == set(rounds) == route_keys(SEEDS)
            and all(set(receipts) == expected_rounds for receipts in rounds.values()),
            "missing round provenance or terminal fits in the merged L1485 output")
    return {
        **expected_fits(EXTENSION_ROUND), "target": EXTENSION_TARGET, "trajectories": len(terminals),
        "terminal_fit_receipts_sha256": terminals, "test_truth_access_count": 0,
        "extension_authorization_sha256": plan["extension_authorization_sha256"],
        "new_main_fits": 450, "new_auxiliary_fits": 150,
        "parallel_seed_provenance": {
            "plan_sha256": plan["parent_plan_sha256"], "boundary_labels": EXTENSION_BOUNDARY,
            "shards": {"replacement": old_digest}, "round_receipts_sha256": rounds,
            "repartition": {"plan_sha256": digest, "boundary_labels": plan["boundary_labels"],
                            "shards": all_shard_digests, "transfer_records_sha256": plan["transfer_records_sha256"]},
        },
    }


def aggregate(root, plan_path, parent_path, authorization, second_parity, third_parity):
    with idle_writer(root):
        record = final_record(root, plan_path, parent_path, authorization, second_parity, third_parity)
        audit_science(root, EXTENSION_TARGET, record["terminal_fit_receipts_sha256"])
        output = root / EXTENSION_COMPLETION_NAME
        _write_json_once(output, record)
        return output


def verify_published_segments(root, completion, authorization_path):
    """Recompute the exact merged seal from content-addressed durable originals."""
    partition = completion["parallel_seed_provenance"]["repartition"]
    folder = plan_root(root, partition["plan_sha256"])
    expected = final_record(root, folder / "plan.json", folder / "parent_plan.json", authorization_path,
                            folder / "second_qualification" / QUALIFICATION_NAME,
                            folder / "third_qualification" / QUALIFICATION_NAME)
    require(completion == expected, "repartitioned L1485 receipt differs from its complete replay")
    authorization = read_json(authorization_path)
    return {"extension_authorization_sha256": completion["extension_authorization_sha256"],
            **{f"new_{key}": value for key, value in authorization["additional_fits"].items()},
            "source_completion_sha256": authorization["source_completion_sha256"],
            "repartition_plan_sha256": partition["plan_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "aggregate"):
        command = subparsers.add_parser(name)
        for flag in ("run-root", "parent-plan", "extension-authorization", "parity", "third-parity"):
            command.add_argument(f"--{flag}", type=lambda path: Path(path).resolve(), required=True)
    subparsers.choices["plan"].add_argument("--boundary", type=int, required=True)
    subparsers.choices["plan"].add_argument("--output", type=Path, required=True)
    subparsers.choices["aggregate"].add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    common = (args.parent_plan, args.extension_authorization, args.parity, args.third_parity)
    if args.command == "plan":
        print(publish_plan(args.run_root, args.output, *common, args.boundary))
    else:
        print(aggregate(args.run_root, args.plan, *common))


if __name__ == "__main__":
    main()
