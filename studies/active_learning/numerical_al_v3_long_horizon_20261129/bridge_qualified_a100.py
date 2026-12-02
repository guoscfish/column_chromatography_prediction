"""Fill the sixteen missing L749 fits on the already qualified second A100."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v2_20261127.states import PREREG, check_inputs
from .admission import admit_trajectory, formal_partition
from .parallel_seed_worker import (
    BUSY, Busy, ROUTES, cuda, exclusive, fit_path, intent, ordinal, qualified, record_finished,
    require, same_uuid, sidecar_path, verify_parity, verify_release,
)
from .phase_integrity import verify_route
from .run_v3 import CONFIG, METHODS, SEEDS, Trajectory, now, starting_round, verify_release_paths


TARGET = 749
TARGET_ROUND = ordinal(TARGET)
OLD_BUDGET = 717
OLD_ROUND = ordinal(OLD_BUDGET)
INITIAL_COUNTS = {"main_fits": 299, "auxiliary_fits": 100}
TERMINAL_COUNTS = {"main_fits": 315, "auxiliary_fits": 100}
NEW_MAIN = TERMINAL_COUNTS["main_fits"] - INITIAL_COUNTS["main_fits"]


def source_snapshot(root, route, number):
    fit = fit_path(root, route, number)
    directory = fit.parent
    extra = {}
    for relative in ("selection_receipt.json", "reveal_receipt.json", "acquisition_artifacts/contract.json"):
        path = directory / relative
        if path.is_file():
            extra[relative] = sha256_file(path)
    return {"round": number, "fit_receipt_sha256": sha256_file(fit), "existing_artifacts_sha256": extra}


def latest_head(root, route):
    parent = root / "rounds" / route
    fits = sorted(int(path.parent.name.removeprefix("round_")) for path in parent.glob("round_*/fit_receipt.json"))
    first = starting_round(route.rsplit("-", 1)[0])
    require(fits and fits == list(range(first, fits[-1] + 1)) and fits[-1] in (OLD_ROUND, TARGET_ROUND),
            f"trajectory does not have the observed contiguous L717/L749 bridge boundary: {route}")
    return fits[-1]


def capture_plan(root, source_queue_sha, parity_sha, uuid):
    heads = {route: source_snapshot(root, route, latest_head(root, route)) for route in sorted(ROUTES)}
    missing = [route for route, head in heads.items() if head["round"] == OLD_ROUND]
    require(len(missing) == NEW_MAIN and all(not route.startswith("hybrid-") for route in missing),
            "observed cut no longer matches its 16 missing non-Hybrid fits")
    computed = Counter()
    for route, head in heads.items():
        method = route.rsplit("-", 1)[0]
        last = head["round"]
        first = starting_round(method)
        computed["main_fits"] += last - first
        for index in range(first, last):
            selection = fit_path(root, route, index).with_name("selection_receipt.json")
            computed["auxiliary_fits"] += sum(not fit["reused"] for fit in seq._json(selection)["auxiliary_fits"])
        terminal = fit_path(root, route, TARGET_ROUND).parent
        require(not (terminal / "selection_receipt.json").exists(),
                f"L749 already has an outgoing selection outside this bridge: {route}")
    require(dict(computed) == INITIAL_COUNTS, "original frozen bridge counts differ from the expected 299/100")
    return {
        "scope": "Recover only the sixteen unsealed L717 to L749 main fits on qualified A100 42002",
        "target": TARGET, "source_queue_sha256": source_queue_sha, "parity_receipt_sha256": parity_sha,
        "frozen_config_sha256": sha256_file(CONFIG), "worker_source_sha256": sha256_file(Path(__file__)),
        "gpu_uuid": uuid, "starting_heads": heads, "missing_routes": missing,
        "initial_counts": INITIAL_COUNTS, "test_truth_access_count": 0,
    }


def verify_plan(root, plan, source_queue_sha, parity_sha, uuid):
    require(
        plan["target"] == TARGET and plan["source_queue_sha256"] == source_queue_sha
        and plan["parity_receipt_sha256"] == parity_sha and same_uuid(plan["gpu_uuid"], uuid)
        and plan["frozen_config_sha256"] == sha256_file(CONFIG)
        and plan["worker_source_sha256"] == sha256_file(Path(__file__))
        and plan["initial_counts"] == INITIAL_COUNTS and plan["test_truth_access_count"] == 0
        and set(plan["starting_heads"]) == ROUTES,
        "bridge resume must use the sealed original scope, code, queue and parity proof",
    )
    missing = []
    for route, head in plan["starting_heads"].items():
        number = head["round"]
        require(number in (OLD_ROUND, TARGET_ROUND), f"incorrect pinned source budget: {route}")
        actual = source_snapshot(root, route, number)
        require(actual["fit_receipt_sha256"] == head["fit_receipt_sha256"] and
                all(actual["existing_artifacts_sha256"].get(name) == digest
                    for name, digest in head["existing_artifacts_sha256"].items()),
                f"the original fit or selection evidence was modified: {route}")
        terminal = fit_path(root, route, TARGET_ROUND).parent
        require(not (terminal / "selection_receipt.json").exists()
                and not fit_path(root, route, TARGET_ROUND + 1).exists(),
                f"bridge cannot accept any outgoing selection beyond L749: {route}")
        if number == OLD_ROUND:
            missing.append(route)
    require(missing == plan["missing_routes"] and len(missing) == NEW_MAIN
            and all(not route.startswith("hybrid-") for route in missing),
            "bridge is authorized to fill only its original sixteen non-Hybrid gaps")


def prepare_operation(root, control, route, declaration):
    path = sidecar_path(control, "intents", route, TARGET_ROUND)
    next_fit = fit_path(root, route, TARGET_ROUND)
    expected = intent(root, route, TARGET_ROUND, declaration)
    if not path.is_file():
        require(not next_fit.exists(), f"non-attributed fit appeared after capture: {route}")
        model = next_fit.parent / "model"
        if model.is_dir():
            # An unsealed cache from the expired worker cannot be charged as a 42002 fit.
            archive = next_fit.parent.parent / "attempts" / next_fit.parent.name / "before_second_a100_bridge"
            archive.parent.mkdir(parents=True, exist_ok=True)
            require(not archive.exists(), f"original unsealed fit is already archived: {route}")
            model.rename(archive)
        seq._write_json_once(path, expected)
    else:
        require(seq._json(path) == expected, f"bridge fit ownership changed: {route}")
    return path


def fill(args, plan, plan_path, stage, uuid, status):
    source_plan_sha = sha256_file(plan_path)
    declaration = {
        "plan_sha256": source_plan_sha, "gpu_uuid": uuid, "target": TARGET,
        "parity_receipt_sha256": plan["parity_receipt_sha256"],
        "source_queue_sha256": plan["source_queue_sha256"],
        "worker_source_sha256": plan["worker_source_sha256"],
    }
    contexts = {}
    queue = [(method, seed) for method in METHODS for seed in SEEDS if f"{method}-{seed}" in plan["missing_routes"]]
    for index, (method, seed) in enumerate(queue):
        route = f"{method}-{seed}"
        status("FILLING_L749", trajectory=route, bridge_fits_sealed=index, bridge_fits_required=NEW_MAIN)
        prepare_operation(args.run_root, args.control, route, declaration)
        if seed not in contexts:
            contexts[seed] = seq.SequentialSeedContext(
                seed, formal_partition(seed), args.run_root / "contexts" / str(seed), PREREG,
            )
        context = contexts[seed]
        admitted = admit_trajectory(context, args.anchor_root, args.stage_a, method,
                                    stage["gpu_uuid"], stage["packages"])
        state = Trajectory(method, context, args.run_root / "rounds" / route, args.anchor_root, admitted)
        state.restore(TARGET_ROUND)
        require(state.round in (OLD_ROUND, TARGET_ROUND), f"missing sealed predecessor: {route}")
        if state.round == OLD_ROUND:
            state.step()
        else:
            state.fit_current()
        require(state.round == TARGET_ROUND, f"bridge did not stop at the declared fit: {route}")
        record_finished(args.run_root, args.control, route, TARGET_ROUND, declaration)
        status("FIT_SEALED", trajectory=route, bridge_fits_sealed=index + 1, bridge_fits_required=NEW_MAIN)
        print(f"V3 qualified 42002 bridge sealed {route} L749 ({index + 1}/{NEW_MAIN})", flush=True)


def independent_seal(root, control, plan, plan_path):
    totals = Counter()
    terminals, attribution, metrics = {}, {}, []
    plan_sha = sha256_file(plan_path)
    for seed in SEEDS:
        split = formal_partition(seed)
        ids = split.sample_id.astype(str).to_numpy()
        l0, u0, validation = (split.loc[split.role.eq(role), "canonical_index"].to_numpy(dtype=int)
                             for role in ("l0", "u0", "validation"))
        truth = RestrictedLabelStore(SOURCE_DATA, split).reveal(ids[validation].tolist(), "initial_fit")
        for method in METHODS:
            route = f"{method}-{seed}"
            count, terminals[route], score = verify_route(root / "rounds" / route, method, seed, TARGET_ROUND,
                                                          ids, l0, u0, validation, truth)
            totals.update(count)
            metrics.append({"method": method, "seed": seed, "active_labels": TARGET, "combined_nrmse": score})
            starting = plan["starting_heads"][route]
            if starting["round"] == TARGET_ROUND:
                require(terminals[route] == starting["fit_receipt_sha256"], f"original L749 fit changed: {route}")
                continue
            seal_path = sidecar_path(control, "round_receipts", route, TARGET_ROUND)
            receipt = seq._json(seal_path)
            old_directory = fit_path(root, route, OLD_ROUND).parent
            require(
                receipt["plan_sha256"] == plan_sha and same_uuid(receipt["gpu_uuid"], plan["gpu_uuid"])
                and receipt["trajectory"] == route and receipt["destination_round"] == TARGET_ROUND
                and receipt["source_fit_receipt_sha256"] == starting["fit_receipt_sha256"]
                and receipt["fit_receipt_sha256"] == terminals[route]
                and receipt["selection_receipt_sha256"] == sha256_file(old_directory / "selection_receipt.json")
                and receipt["reveal_receipt_sha256"] == sha256_file(old_directory / "reveal_receipt.json")
                and receipt["intent_sha256"] == sha256_file(sidecar_path(control, "intents", route, TARGET_ROUND))
                and receipt["test_truth_access_count"] == 0,
                f"bridge artifact or physical provenance changed: {route}",
            )
            attribution[route] = sha256_file(seal_path)
    require(all(totals[key] == count for key, count in TERMINAL_COUNTS.items())
            and totals["ordered_transitions"] == TERMINAL_COUNTS["main_fits"] and len(attribution) == NEW_MAIN,
            "independent ordered cohort or fit accounting does not match all thirty L749 tracks")
    return {
        "status": "PASS", "target": TARGET, "trajectories": len(terminals), **totals,
        "new_main_fits": NEW_MAIN, "new_auxiliary_fits": 0,
        "original_l749_fits_retained": len(terminals) - len(attribution),
        "plan_sha256": plan_sha, "source_queue_sha256": plan["source_queue_sha256"],
        "parity_receipt_sha256": plan["parity_receipt_sha256"], "gpu_uuid": plan["gpu_uuid"],
        "terminal_fit_receipts_sha256": terminals, "second_a100_fit_attribution_sha256": attribution,
        "terminal_metrics": metrics, "test_truth_access_count": 0,
    }


def run(args):
    verify_release_paths(args.run_root, args.stage_a, args.anchor_root, args.lease_root)
    require(not args.control.is_relative_to(args.run_root) and not args.run_root.is_relative_to(args.control)
            and len({args.control, args.phase_one_control, args.handoff_control}) == 3,
            "bridge control must be distinct from original V3 output and supervisor controls")
    require(args.phase_one_control.is_dir() and args.handoff_control.is_dir(), "original GPFS controls are required")
    args.control.mkdir(parents=True, exist_ok=True)
    queue = args.run_root / "queue_contract.json"
    historical, source_sha = seq._json(queue), sha256_file(queue)
    stage = verify_release(args.run_root, args.stage_a, historical)
    parity_sha = sha256_file(args.parity)
    proof = verify_parity(args.parity, parity_sha, source_sha, historical)
    uuid = cuda.physical_gpu_uuid(args.gpu)
    require(same_uuid(uuid, qualified.SECOND_A100) and same_uuid(uuid, proof["gpu_uuid"]),
            "bridge requires the actual qualified 42002 A100")
    cuda.bind_cuda_before_runtime(args.gpu)
    check_inputs()
    legacy = cuda.legacy_adapter()

    def status(state, **detail):
        atomic_json(args.control / "status.json", {"state": state, "utc": now(), "gpu_uuid": uuid, **detail})

    with ExitStack() as guards:
        try:
            exclusive(guards, args.control / ".bridge.lock")
        except Busy as error:
            print(error, flush=True)
            return BUSY
        try:
            exclusive(guards, args.handoff_control / "handoff.lock")
            exclusive(guards, args.phase_one_control / "supervisor.lock")
            exclusive(guards, args.run_root / ".worker.lock")
            require(not (args.run_root / "phase_1_completed.json").exists()
                    and not (args.run_root / "parallel/active_813.json").exists(),
                    "cannot fill to L749 after the Phase 1 launch boundary has changed")
            plan_path = args.control / "bridge_plan.json"
            if not plan_path.is_file():
                seq._write_json_once(plan_path, capture_plan(args.run_root, source_sha, parity_sha, uuid))
            plan = seq._json(plan_path)
            verify_plan(args.run_root, plan, source_sha, parity_sha, uuid)
            if not all(fit_path(args.run_root, route, TARGET_ROUND).is_file()
                       and sidecar_path(args.control, "round_receipts", route, TARGET_ROUND).is_file()
                       for route in plan["missing_routes"]):
                with ExitStack() as gpu:
                    try:
                        gpu.enter_context(cuda.physical_gpu_lease(args.lease_root, args.gpu))
                    except RuntimeError as error:
                        if "has an active" not in str(error):
                            raise
                        raise Busy(str(error)) from error
                    _, packages = legacy.frozen_inputs()
                    device = legacy.configure_device()
                    cuda.verified_cuda_uuid(device, uuid)
                    require(packages == stage["packages"] and torch.cuda.get_device_name(device) == proof["gpu"]
                            and list(torch.cuda.get_device_capability(device)) == proof["device_capability"]
                            and torch.version.cuda == proof["cuda"] and torch.backends.cudnn.version() == proof["cudnn"]
                            and torch.are_deterministic_algorithms_enabled(), "qualified CUDA environment changed")
                    with legacy.cuda_adapter(device):
                        fill(args, plan, plan_path, stage, uuid, status)
            status("AUDITING_L749")
            verify_plan(args.run_root, plan, source_sha, parity_sha, uuid)
            with threadpool_limits(limits=2):
                receipt = independent_seal(args.run_root, args.control, plan, plan_path)
            completed = args.control / "bridge_completed.json"
            seq._write_json_once(completed, receipt)
            status("COMPLETE", main_fits=315, auxiliary_fits=100, new_main_fits=NEW_MAIN,
                   trajectories=len(ROUTES), completion_sha256=sha256_file(completed))
        except Busy as error:
            status("WAITING_FOR_EXCLUSIVE_RESOURCES", reason=str(error))
            return BUSY
        except Exception as error:
            status("STOPPED_REVIEW_REQUIRED", error=str(error))
            raise
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = ("run-root", "control", "parity", "phase-one-control", "handoff-control", "anchor-root", "stage-a", "lease-root")
    for name in paths:
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--gpu", required=True, type=int)
    args = parser.parse_args()
    for name in paths:
        field = name.replace("-", "_")
        setattr(args, field, getattr(args, field).resolve())
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
