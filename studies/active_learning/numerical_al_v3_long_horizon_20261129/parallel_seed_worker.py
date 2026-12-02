"""Run an immutable, parity-qualified whole-seed V3 worker on one physical GPU."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
from pathlib import Path

import torch

from src.qgeognn_al.active_learning_v2 import sequential_acquisition, sequential_protocol, sequential_runner as seq
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v2_20261127 import cuda_hardware_parity as thresholds
from ..numerical_al_v2_20261127.states import PREREG, check_inputs
from .admission import admit_trajectory, formal_partition
from . import qualify_second_a100 as qualified
from .extension_contract import EXTENSION_BOUNDARY, EXTENSION_ROUND, EXTENSION_TARGET, verify_extension_authorization
from .run_v3 import (
    BATCH_SIZE, CONFIG, FINAL_ROUNDS, FIRST_BUDGET, METHODS, SEEDS, STUDY, Trajectory,
    cuda, now, phase_one_gate, same_uuid, starting_round, verify_chemical_qualification,
    verify_frozen_config, verify_release_paths,
)


BUSY = 75
WAITING_FOR_PEER = 76
ROUTES = {f"{method}-{seed}" for method in METHODS for seed in SEEDS}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def ordinal(labels):
    require((labels - FIRST_BUDGET) % BATCH_SIZE == 0, "budget is outside the B32 grid")
    return (labels - FIRST_BUDGET) // BATCH_SIZE


@contextmanager
def extension_budget_scope():
    """Give the verified L1485 worker the next 15 B32 rounds in the legacy helpers."""
    original_budgets = sequential_protocol.ACTIVE_LABEL_BUDGETS
    original_rounds = sequential_acquisition.ACQUISITION_ROUNDS
    added_budgets = tuple(range(EXTENSION_BOUNDARY + BATCH_SIZE, EXTENSION_TARGET + BATCH_SIZE, BATCH_SIZE))
    try:
        sequential_protocol.ACTIVE_LABEL_BUDGETS = original_budgets + added_budgets
        sequential_acquisition.ACQUISITION_ROUNDS = EXTENSION_ROUND
        yield
    finally:
        sequential_protocol.ACTIVE_LABEL_BUDGETS = original_budgets
        sequential_acquisition.ACQUISITION_ROUNDS = original_rounds


def fit_path(root, route, number):
    return root / "rounds" / route / f"round_{number:02d}" / "fit_receipt.json"


def sidecar_path(directory, group, route, number):
    return directory / group / route / f"round_{number:02d}.json"


def verify_parity(path, pin, source_queue_sha, historical):
    receipt = seq._json(path)
    require(
        sha256_file(path) == pin
        and receipt["status"] == "PASS"
        and receipt["source_queue_sha256"] == source_queue_sha
        and receipt["v3_config_sha256"] == sha256_file(CONFIG)
        and receipt["program_sha256"] == sha256_file(Path(qualified.__file__))
        and receipt["config_sha256"] == thresholds.CONFIG_SHA256 == sha256_file(thresholds.CONFIG_FILE)
        and receipt["reference_inputs_sha256"] == sha256_file(path.with_name("reference_inputs.json"))
        and same_uuid(receipt["original_gpu_uuid"], historical["gpu_uuid"])
        and same_uuid(receipt["gpu_uuid"], qualified.SECOND_A100)
        and not same_uuid(receipt["gpu_uuid"], historical["gpu_uuid"])
        and receipt["gpu"] == historical["gpu_model"]
        and receipt["device_capability"] == [8, 0]
        and receipt["deterministic_algorithms"] is True
        and receipt["packages"] == historical["packages"]
        and receipt["seeds"] == receipt["passed_seeds"] == list(SEEDS)
        and receipt["budget"] == qualified.BUDGET
        and (receipt["parity_refits"], receipt["newly_revealed_candidate_labels"], receipt["test_truth_access_count"])
            == (len(SEEDS), 0, 0),
        "replacement A100 parity must match the original V3 queue and frozen scientific contract",
    )
    references = seq._json(path.with_name("reference_inputs.json"))
    require(references["source_queue_sha256"] == source_queue_sha
            and [record["seed"] for record in references["plans"]] == list(SEEDS),
            "replacement parity reference does not match frozen seed roster")
    require(set(receipt["per_seed_receipts"]) == {str(seed) for seed in SEEDS}, "incomplete replacement parity evidence")
    rows = []
    for source in references["plans"]:
        seed = source["seed"]
        file = path.parent / f"seed_{seed}" / "seed_parity.json"
        row = seq._json(file)
        require(
            sha256_file(file) == receipt["per_seed_receipts"][str(seed)]
            and row["source"] == source and row["seed"] == seed
            and row["seed_pass"] is True and row["own_history_gate"] is True
            and row["newly_revealed_candidate_labels"] == row["test_truth_access_count"] == 0,
            f"replacement parity proof changed for seed {seed}",
        )
        rows.append(row)
    config = seq._json(thresholds.CONFIG_FILE)
    for row in rows:
        require(all(thresholds.metric_gate(row["fixed_checkpoint_delta"], config, "fixed_checkpoint").values())
                and all(thresholds.metric_gate(row["refit_delta"], config, "refit").values())
                and row["refit_checkpoint_history_combined_abs_delta"] <=
                config["refit_checkpoint_to_its_own_history_max_combined_nrmse_delta"],
                f"replacement parity metric gate disagrees for seed {row['seed']}")
    _, passed, mean_delta = qualified.decide(rows, config)
    require(passed == list(SEEDS)
            and mean_delta == receipt["mean_absolute_combined_nrmse_delta"]
            and mean_delta <= config["refit_mean_absolute_combined_nrmse_delta"],
            "replacement parity mean drift exceeds the frozen gate")
    return receipt


def verify_plan_roster(plan, historical_uuid, new_uuid):
    cut, target = plan["boundary_labels"], plan["target"]
    windows = ((749, 813), (781, 813), (813, 1005), (EXTENSION_BOUNDARY, EXTENSION_TARGET))
    require(plan["schema_version"] == 1 and (cut, target) in windows,
            "parallel V3 boundary or target is outside the registered continuation")
    shards = plan["shards"]
    require(len(shards) == 2 and {shard["name"] for shard in shards} == {"original", "replacement"},
            "parallel V3 needs exactly the original and qualified replacement shard")
    whole = {shard["name"]: shard for shard in shards}
    original, replacement = (whole[name] for name in ("original", "replacement"))
    selected_seeds = original["seeds"] + replacement["seeds"]
    require(
        all(shard["seeds"] == [seed for seed in SEEDS if seed in shard["seeds"]]
            for shard in shards)
        and len(original["seeds"]) == 3 and len(replacement["seeds"]) == 2
        and len(selected_seeds) == len(set(selected_seeds)) == len(SEEDS)
        and set(selected_seeds) == set(SEEDS)
        and same_uuid(original["gpu_uuid"], historical_uuid)
        and same_uuid(replacement["gpu_uuid"], new_uuid)
        and not same_uuid(original["gpu_uuid"], replacement["gpu_uuid"])
        and set(plan["boundary_fit_receipts_sha256"]) == ROUTES,
        "parallel assignment must be a complete, disjoint whole-seed partition on the qualified pair",
    )
    return whole


def verify_release(root, stage_a, historical):
    stage = seq._json(stage_a / "queue_contract.json")
    verify_frozen_config(stage)
    require(
        historical["runner_sha256"] == sha256_file(STUDY / "run_v3.py")
        and historical["frozen_config_sha256"] == sha256_file(CONFIG)
        and historical["fixed_chemical_qualification_sha256"] == verify_chemical_qualification()
        and historical["source_stage_a_queue_sha256"] == sha256_file(stage_a / "queue_contract.json")
        and historical["gpu_model"] == stage["gpu"]
        and same_uuid(historical["gpu_uuid"], stage["gpu_uuid"])
        and historical["packages"] == stage["packages"]
        and historical["seeds"] == list(SEEDS) and historical["methods"] == list(METHODS)
        and historical["test_truth_access_count"] == 0,
        f"original V3 run contract cannot be reconstructed: {root}",
    )
    for directory, inventory in ((STUDY, historical["study_source_sha256"]),
                                 (cuda.STUDY, historical["v2_source_sha256"])):
        require(all(sha256_file(directory / name) == expected for name, expected in inventory.items()),
                f"a pinned scientific source has changed: {directory}")
    return stage


def verify_boundary(root, plan):
    cut = ordinal(plan["boundary_labels"])
    for route, expected in plan["boundary_fit_receipts_sha256"].items():
        method, seed = route.rsplit("-", 1)
        path = fit_path(root, route, cut)
        receipt = seq._json(path)
        require(
            sha256_file(path) == expected and (
                receipt["method"], receipt["seed"], receipt["round"],
                receipt["active_labels"], receipt["test_truth_access_count"],
            ) == (method, int(seed), cut, plan["boundary_labels"], 0),
            f"common cut fit differs from declaration: {route}",
        )


def load_contract(args):
    plan_sha = sha256_file(args.plan)
    plan = seq._json(args.plan)
    old_queue = args.output / "queue_contract.json"
    source_queue_sha = sha256_file(old_queue)
    historical = seq._json(old_queue)
    require(plan["source_queue_sha256"] == source_queue_sha
            and plan["frozen_config_sha256"] == sha256_file(CONFIG),
            "parallel plan has a different source queue or frozen configuration")
    stage = verify_release(args.output, args.stage_a, historical)
    proof = verify_parity(args.parity, plan["parity_receipt_sha256"], source_queue_sha, historical)
    shards = verify_plan_roster(plan, historical["gpu_uuid"], proof["gpu_uuid"])
    verify_boundary(args.output, plan)
    review_sha = phase_one_gate(args.output, args.phase_one_review) if plan["target"] == 1005 else None
    require(review_sha == plan["phase_1_review_sha256"] and (plan["target"] == 1005) == bool(args.phase_one_review),
            "parallel phase cannot proceed without its exact authorized review")
    if plan["target"] == EXTENSION_TARGET:
        authorization = args.extension_authorization
        require(authorization is not None, "L1485 requires its extension authorization")
        require(verify_extension_authorization(args.output, authorization) == plan.get("extension_authorization_sha256")
                and seq._json(authorization)["shards"] == plan["shards"],
                "L1485 plan differs from its authorized extension or L1005 shard ownership")
        active = args.output / "parallel" / f"active_{EXTENSION_TARGET}.json"
        require(active.is_file() and seq._json(active) == {"plan_sha256": plan_sha},
                "the L1485 plan has not been published")
    else:
        require(args.extension_authorization is None and "extension_authorization_sha256" not in plan,
                "extension authorization applies only to the L1485 plan")
    return plan, plan_sha, stage, proof, shards[args.shard]


def exclusive(stack, path, mode=fcntl.LOCK_EX):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = stack.enter_context(path.open("a"))
    try:
        fcntl.flock(lock, mode | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise Busy(f"waiting for {path.name}") from error


class Busy(RuntimeError):
    pass


def pin_plan(output, target, plan_sha, phase_review=None):
    directory = output / "parallel"
    with ExitStack() as guard:
        exclusive(guard, directory / ".plan.lock")
        seq._write_json_once(directory / f"active_{target}.json", {"plan_sha256": plan_sha})
        if phase_review is not None:
            seq._write_json_once(output / "phase_2_authorization.json", {"phase_1_review_sha256": phase_review})


def counts(seeds, number):
    main = len(seeds) * sum(number - starting_round(method) for method in METHODS)
    auxiliary = len(seeds) * 2 * (number - starting_round("hybrid"))
    return main, auxiliary


def jobs(seeds, start, stop):
    return ((number, method, seed) for number in range(start, stop) for method in METHODS for seed in seeds)


def intent(root, route, number, declaration):
    source = fit_path(root, route, number - 1)
    return {**declaration, "trajectory": route, "source_round": number - 1, "destination_round": number,
            "source_fit_receipt_sha256": sha256_file(source)}


def check_existing_operations(root, directory, route, cut, end, declaration):
    for number in range(cut + 1, end + 1):
        next_fit = fit_path(root, route, number)
        previous = fit_path(root, route, number - 1).parent
        if (next_fit.parent.exists() or (previous / "selection_receipt.json").exists()
                or (previous / "acquisition_artifacts").exists()):
            file = sidecar_path(directory, "intents", route, number)
            require(file.is_file() and seq._json(file) == intent(root, route, number, declaration),
                    f"post-cut artifacts have no operation bound to this worker: {route} r{number}")


def record_finished(root, directory, route, number, declaration):
    next_fit = fit_path(root, route, number)
    old_directory = fit_path(root, route, number - 1).parent
    pending = sidecar_path(directory, "intents", route, number)
    record = intent(root, route, number, declaration)
    require(seq._json(pending) == record, f"worker assignment changed before round seal: {route}")
    seq._write_json_once(sidecar_path(directory, "round_receipts", route, number), {
        **record, "intent_sha256": sha256_file(pending),
        "fit_receipt_sha256": sha256_file(next_fit),
        "selection_receipt_sha256": sha256_file(old_directory / "selection_receipt.json"),
        "reveal_receipt_sha256": sha256_file(old_directory / "reveal_receipt.json"),
        "test_truth_access_count": 0,
    })


def peer_completed(output, plan_root, shard, number):
    return all(
        fit_path(output, f"{method}-{seed}", number).is_file()
        and sidecar_path(plan_root / shard["name"], "round_receipts", f"{method}-{seed}", number).is_file()
        for seed in shard["seeds"] for method in METHODS
    )


def run_chunk(args, plan, stage, assignment, directory, declaration):
    seeds = assignment["seeds"]
    boundary = ordinal(plan["boundary_labels"])
    target = EXTENSION_ROUND if plan["target"] == EXTENSION_TARGET else FINAL_ROUNDS[plan["target"]]
    states, contexts = {}, {}
    for seed in seeds:
        contexts[seed] = seq.SequentialSeedContext(
            seed, formal_partition(seed), args.output / "contexts" / str(seed), PREREG,
        )
    for method in METHODS:
        for seed in seeds:
            route = f"{method}-{seed}"
            check_existing_operations(args.output, directory, route, boundary, target, declaration)
            terminal_directory = fit_path(args.output, route, target).parent
            require(not (terminal_directory / "selection_receipt.json").exists()
                    and not fit_path(args.output, route, target + 1).exists(),
                    f"trajectory has an outgoing selection past its authorized endpoint: {route}")
            context = contexts[seed]
            # The UUID here describes the old Stage A evidence, not the worker device.
            admitted = admit_trajectory(context, args.anchor_root, args.stage_a, method, stage["gpu_uuid"], stage["packages"])
            state = Trajectory(method, context, args.output / "rounds" / route, args.anchor_root, admitted)
            state.restore(target)
            require(state.round >= boundary, f"the restored trajectory has a gap before the cut: {route}")
            last = state.round if (state.directory / "fit_receipt.json").is_file() else state.round - 1
            for number in range(boundary + 1, last + 1):
                record_finished(args.output, directory, route, number, declaration)
            states[(method, seed)] = state
    old_main, old_aux = counts(seeds, boundary)

    def report(status, active=None, **extra):
        progress = {state.id: state.progress() for state in states.values()}
        main, auxiliary = (sum(row[key] for row in progress.values()) for key in ("main_fits", "auxiliary_fits"))
        value = {**declaration, "status": status, "updated_utc": now(), "active": active, "progress": progress,
                 "main_fits": main, "auxiliary_fits": auxiliary, "new_main_fits": main - old_main,
                 "new_auxiliary_fits": auxiliary - old_aux, "test_truth_access_count": 0, **extra}
        atomic_json(directory / "status.json", value)
        return value

    report("RUNNING")
    invocations = 0
    peer = next(shard for shard in plan["shards"] if shard["name"] != assignment["name"])
    for source_round, method, seed in jobs(seeds, boundary, target):
        state = states[(method, seed)]
        destination = source_round + 1
        if state.round >= destination and fit_path(args.output, state.id, destination).is_file():
            continue
        if any(path.exists() for path in args.stop_file):
            report("PAUSED")
            return 0
        if args.limit_peer_lead and source_round > boundary and not peer_completed(
            args.output, directory.parent, peer, source_round
        ):
            report("WAITING_FOR_PEER", waiting_on_budget=FIRST_BUDGET + BATCH_SIZE * source_round)
            return 0 if invocations else WAITING_FOR_PEER
        require(state.round in (source_round, destination), f"trajectory skipped an authorized round: {state.id}")
        report("RUNNING", {"trajectory": state.id, "source_round": source_round})
        try:
            pending = sidecar_path(directory, "intents", state.id, destination)
            seq._write_json_once(pending, intent(args.output, state.id, destination, declaration))
            if state.round == destination:
                # A prior process sealed/revealed this exact selection but did not seal its fit.
                record = state.fit_current()
                state.main_fits += 1
                state.run_fit_seconds += record["training_timing"]["training_validation_checkpoint_seconds"]
            else:
                state.step()
            record_finished(args.output, directory, state.id, destination, declaration)
        except Exception as error:
            report("FAILED", {"trajectory": state.id, "source_round": source_round}, error=str(error))
            raise
        invocations += 1
        print(f"V3 {assignment['name']} SEALED {state.id} L{len(state.labeled)}", flush=True)
        if (args.stop_after_main_fits and invocations >= args.stop_after_main_fits
                and any(state.round != target or not (state.directory / "fit_receipt.json").is_file()
                        for state in states.values())):
            report("PAUSED")
            return 0
    main, auxiliary = counts(seeds, target)
    terminal = {state.id: sha256_file(fit_path(args.output, state.id, target)) for state in states.values()}
    before = report("SEALING")
    require((before["main_fits"], before["auxiliary_fits"]) == (main, auxiliary),
            "shard fit receipts do not meet the authorized count")
    seq._write_json_once(directory / "completed.json", {
        **declaration, "trajectories": len(states), "main_fits": main, "auxiliary_fits": auxiliary,
        "new_main_fits": main - old_main, "new_auxiliary_fits": auxiliary - old_aux,
        "terminal_fit_receipts_sha256": terminal, "test_truth_access_count": 0,
    })
    report("COMPLETE")
    return 0


def run(args):
    verify_release_paths(args.output, args.stage_a, args.anchor_root, args.lease_root)
    check_inputs()
    plan, plan_sha, stage, proof, assignment = load_contract(args)
    uuid = cuda.physical_gpu_uuid(args.gpu)
    require(same_uuid(uuid, assignment["gpu_uuid"]), "physical GPU does not belong to the assigned whole-seed shard")
    cuda.bind_cuda_before_runtime(args.gpu)
    legacy = cuda.legacy_adapter()
    directory = args.output / "parallel" / plan_sha / assignment["name"]
    try:
        with ExitStack() as guard:
            exclusive(guard, args.output / ".worker.lock", mode=fcntl.LOCK_SH)
            pin_plan(args.output, plan["target"], plan_sha, plan["phase_1_review_sha256"])
            exclusive(guard, directory / ".worker.lock")
            for seed in assignment["seeds"]:
                for method in METHODS:
                    exclusive(guard, args.output / "parallel" / "trajectory_locks" / f"{method}-{seed}.lock")
            try:
                guard.enter_context(cuda.physical_gpu_lease(args.lease_root, args.gpu))
            except RuntimeError as error:
                if "has an active" not in str(error):
                    raise
                raise Busy(str(error)) from error
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, assignment["gpu_uuid"])
            require(
                packages == stage["packages"] and torch.cuda.get_device_name(device) == stage["gpu"]
                and list(torch.cuda.get_device_capability(device)) == proof["device_capability"]
                and torch.version.cuda == proof["cuda"] and torch.backends.cudnn.version() == proof["cudnn"]
                and torch.are_deterministic_algorithms_enabled(),
                "worker does not match the qualified CUDA runtime",
            )
            declaration = {
                "plan_sha256": plan_sha, "shard": assignment["name"], "gpu_uuid": uuid,
                "target": plan["target"], "boundary_labels": plan["boundary_labels"], "seeds": assignment["seeds"],
                "worker_source_sha256": sha256_file(Path(__file__)),
                "parity_receipt_sha256": plan["parity_receipt_sha256"],
            }
            if plan["target"] == EXTENSION_TARGET:
                declaration["extension_authorization_sha256"] = plan["extension_authorization_sha256"]
                guard.enter_context(extension_budget_scope())
            seq._write_json_once(directory / "worker_contract.json", declaration)
            with legacy.cuda_adapter(device):
                return run_chunk(args, plan, stage, assignment, directory, declaration)
    except Busy as error:
        print(f"V3 SHARD BUSY: {error}", flush=True)
        return BUSY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = ("plan", "parity", "anchor-root", "stage-a", "lease-root", "output")
    for path in paths:
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--shard", required=True, choices=("original", "replacement"))
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--phase-one-review", type=Path)
    parser.add_argument("--extension-authorization", type=Path)
    parser.add_argument("--stop-after-main-fits", type=int)
    parser.add_argument("--stop-file", type=Path, action="append", default=[])
    parser.add_argument("--limit-peer-lead", action="store_true")
    args = parser.parse_args()
    if args.stop_after_main_fits is not None and args.stop_after_main_fits < 1:
        parser.error("the chunk fit limit must be positive")
    for path in (*paths, "phase-one-review", "extension-authorization"):
        field = path.replace("-", "_")
        value = getattr(args, field)
        if value is not None:
            setattr(args, field, value.resolve())
    args.stop_file = [path.resolve() for path in args.stop_file]
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
