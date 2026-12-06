"""Resume only seed 2357 in an independently authorized recovery namespace."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import time
from uuid import uuid4

import torch

from . import continuation as base


SEED = 2357
START = 5
PREFIX = "a1"
FROZEN_TERMINAL_SHA = "ff14b1247f959bd658db6af334f508390ddb59d0ff49bb96b4edf38bf0b94290"
FROZEN_REQUEST_SHA = "ccd5da7eb45d2c6ac8c0d065cce4167708d9ab71a11c1e40d79ae78384559424"
FROZEN_L493_CHECKPOINT = "1479737709223496fdbf8bedeba5096eab66b6c793424bbdf09922e0a6ff6364"


def old_request(args):
    return args.original / "outbox" / base.primary_id(SEED, START) / "request.json"


def bind_origin(args, packages, gpu):
    stage, route = base.qualification(args, packages, gpu, publish=False)
    contract = base.read(args.original / "contract.json")
    terminal_path = args.original / "terminal_failures" / f"{SEED}.json"
    terminal = base.read(terminal_path)
    old_route = args.original / "pure" / "rounds" / f"B-{SEED}"
    final = old_route / f"round_{START:02d}"
    source_fit_path = final / "fit_receipt.json"
    source_fit = base.read(source_fit_path)
    base.require(
        base.sha(terminal_path) == FROZEN_TERMINAL_SHA
        and terminal["status"] == "TERMINAL_SCIENTIFIC_FAILURE"
        and terminal["seed"] == SEED and terminal["source_round"] == START
        and terminal["a2_handoff_available"] is False
        and terminal["file_sha256"]["source_fit_receipt"] == base.sha(source_fit_path)
        and terminal["file_sha256"]["primary_request"] == base.sha(old_request(args)) == FROZEN_REQUEST_SHA
        and source_fit["fit"]["checkpoint_sha256"] == base.sha(final / "model/best.pt") == FROZEN_L493_CHECKPOINT
        and source_fit["active_labels"] == base.BUDGETS[START]
        and source_fit["test_truth_access_count"] == 0
        and not any((final / name).exists() for name in (
            "executed_proposal.json", "selection_receipt.json", "reveal_receipt.json"))
        and contract["gpu_uuid"] == gpu and contract["packages"] == packages
        and contract["source_task_d_contract_sha256"] == base.sha(args.source / "contract.json")
        and contract["source_stage_a_contract_sha256"] == base.sha(args.stage_a / "queue_contract.json")
        and base.read(args.original / "qualification_release.json") == route,
        "the original terminal failure, unrevealed L493 state, or qualified execution environment changed",
    )
    earlier_closures = {}
    for arm in ("pure", "switch"):
        marker = args.original / arm / "eligible_complete.json"
        status = base.read(marker)
        base.require(status["status"] == "PARTIAL" and status["planned_seeds"] == list(base.SEEDS)
                     and status["completed_seeds"] == [seed for seed in base.SEEDS if seed != SEED],
                     "the original four-seed result cannot be rewritten by this recovery")
        earlier_closures[arm] = base.sha(marker)
    base.once(args.output / "contract.json", {
        **contract, "study": "independently authorized seed 2357 recovery",
        "seeds": [SEED], "initial_round": START, "main_fit_caps": {"A1": 5, "A2": 4},
        "accepted_llm_cap": 5, "gradient_bank_cap": 4, "job_prefix": PREFIX,
        "original_run": str(args.original), "original_contract_sha256": base.sha(args.original / "contract.json"),
        "original_terminal_failure_sha256": FROZEN_TERMINAL_SHA,
        "original_eligible_completion_sha256": earlier_closures,
        "last_valid_fit_receipt_sha256": base.sha(source_fit_path),
        "last_valid_checkpoint_sha256": FROZEN_L493_CHECKPOINT,
        "replayed_primary_request_sha256": FROZEN_REQUEST_SHA,
        "new_paid_scientific_repair_cap_per_proposal": 1,
        "test_truth_access_count": 0,
    })
    base.once(args.output / "qualification_release.json", route)
    return stage, route, old_route


def clone_prefix(args, old_route):
    """Copy the accepted prefix while keeping the former r5 proposal outside the new lineage."""
    new_route = args.output / "pure" / "rounds" / f"B-{SEED}"
    new_route.mkdir(parents=True, exist_ok=True)
    base.archive_file(old_route / "source.json", new_route / "source.json")
    for index in range(base.INITIAL, START + 1):
        name = f"round_{index:02d}"
        source, target = old_route / name, new_route / name
        fit = base.read(source / "fit_receipt.json")
        base.require((fit["seed"], fit["round"], fit["test_truth_access_count"]) == (SEED, index, 0),
                     f"scientific prefix identity changed at {source}")
        protected = base.v3.files_under(source)
        if target.is_dir():
            base.v3.verify_files(target, protected)
            continue
        preserved = new_route / f".copy-{name}-{uuid4().hex}"
        shutil.copytree(source, preserved)
        base.v3.verify_files(preserved, protected)
        preserved.replace(target)


def stage_request(args, state, fit):
    if state.round != START:
        return base.scientific_stage(args, state, fit)
    current = base.original._stage_state(state, args.data_root, fit)
    previous = base.read(old_request(args))
    stage = base.resume.bind_existing_stage(current, previous, base.primary_id(SEED, START))
    new_id = base.primary_id(SEED, START, PREFIX)
    request = {**previous, "job_id": new_id}
    path = args.output / "outbox" / new_id / "request.json"
    base.once(path, request)
    base.once(path.with_name("replay_binding.json"), {
        "original_request_sha256": FROZEN_REQUEST_SHA, "recovery_request_sha256": base.sha(path),
        "identical_scientific_messages_and_binding": True,
        "checkpoint_sha256": FROZEN_L493_CHECKPOINT, "test_truth_access_count": 0,
    })
    return stage, path, request


def report_progress(args, gpu, state):
    root = args.output
    progress = {}
    expected = {"A1": (root / "pure" / "rounds" / f"B-{SEED}", START, 5),
                "A2": (root / "switch" / "rounds" / f"IVR-{SEED}", base.SPLIT, 4)}
    for arm, (route, origin, cap) in expected.items():
        known, fits = None, 0
        for index in range(origin, base.TERMINAL + 1):
            node = route / f"round_{index:02d}"
            fit = node / "fit_receipt.json"
            if not fit.is_file():
                break
            record = base.read(fit)
            base.require((record["seed"], record["round"], record["active_labels"], record["test_truth_access_count"])
                         == (SEED, index, base.BUDGETS[index], 0), "unexpected fitted state in recovery")
            if index > origin:
                base.require(record["reused_stage_a"] is False, "the new fit unexpectedly reused the original trajectory")
                fits += 1
            if arm == "A1" and not (node / "llm_state.json").is_file():
                break
            if arm == "A1" and index == base.SPLIT and not (root / "handoffs" / str(SEED) / "manifest.json").is_file():
                break
            known = index
        progress[arm] = {"last_sealed_round": known, "last_sealed_budget": base.BUDGETS[known] if known else None,
                         "new_fits": fits, "new_fit_cap": cap}
    if all(point["last_sealed_round"] == base.TERMINAL for point in progress.values()):
        proposals = sorted((root / "outbox").glob("*/accepted_proposal.json"))
        banks = sorted((root / "gradient_cache").glob("*.json"))
        base.require(len(proposals) == 5 and len(banks) == 4, "the completed recovery exceeded its proposal or bank scope")
        result = {"status": "COMPLETE", "recovery_seed": SEED, "gpu_uuid": gpu, "progress": progress,
                  "new_A1_proposals": len(proposals), "new_A2_banks": len(banks),
                  "terminal_fit_receipts_sha256": {arm: base.sha(route / "round_10" / "fit_receipt.json")
                                                   for arm, (route, _, _) in expected.items()},
                  "contract_sha256": base.sha(root / "contract.json"),
                  "original_terminal_failure_sha256": FROZEN_TERMINAL_SHA, "test_truth_access_count": 0}
        base.once(root / "complete.json", result)
        state = "COMPLETE"
    status_path = root / ("switch_status.json" if args.mode == "switch" else "status.json")
    base.original.atomic_json(status_path, {"status": state, "mode": args.mode, "round": args.round,
                                           "gpu_uuid": gpu, "progress": progress, "test_truth_access_count": 0})
    print(f"{args.mode} seed {SEED} L{base.BUDGETS[args.round]}: {state}", flush=True)


def run(args, packages, gpu):
    original_stage, qualified_route, old_route = bind_origin(args, packages, gpu)
    clone_prefix(args, old_route)
    if time.time() + (480 if args.mode == "switch" else 150) >= args.deadline_unix:
        report_progress(args, gpu, "PAUSED_FOR_DEADLINE")
        return
    if args.mode == "switch":
        state = base.switch_state(args, SEED)
        if state is None:
            report_progress(args, gpu, "WAITING_FOR_L525")
            return
        state.restore(args.round)
        base.require(state.round == args.round, "missing a previous recovered IVR transition")
        state.step()
        report_progress(args, gpu, "SEALED")
        return

    state = base.prepare_state(args, SEED, original_stage)
    state.restore(args.round)
    base.require(state.round == args.round, "missing a previous recovered scientific transition")
    fit = state.fit_current()
    stage, path, request = stage_request(args, state, fit)
    if args.mode == "stage":
        report_progress(args, gpu, "STAGED")
        return
    proposal, receipt, waiting = base.decision(stage, path, request, qualified_route)
    if waiting is not None:
        report_progress(args, gpu, waiting)
        return
    next_fit = base.advance(args, state, stage, fit, proposal, receipt)
    if state.round < base.TERMINAL and time.time() + 150 < args.deadline_unix:
        stage_request(args, state, next_fit)
    report_progress(args, gpu, "SEALED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "original", "source", "data-root", "anchor-root", "stage-a", "lease-root"):
        parser.add_argument("--" + name, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--mode", choices=("stage", "advance", "switch"), required=True)
    parser.add_argument("--round", type=int, choices=range(START, base.TERMINAL), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--deadline-unix", type=int, required=True)
    args = parser.parse_args()
    args.job_prefix = PREFIX
    if args.mode == "switch" and args.round < base.SPLIT:
        parser.error("the recovery IVR branch starts at a new L525")
    for original in (args.original, args.source):
        if original.is_relative_to(args.output) or args.output.is_relative_to(original):
            parser.error("recovery output must be isolated from the original study")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    gpu = base.cuda.bind_cuda_before_runtime(args.gpu)
    base.require(args.lease_root.name == gpu, "recovery lease is for a different physical GPU")
    base.original.check_inputs()
    legacy = base.cuda.legacy_adapter()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".node.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with base.cuda.physical_gpu_lease(args.lease_root, args.gpu):
                _, packages = legacy.frozen_inputs()
                device = legacy.configure_device()
                base.cuda.verified_cuda_uuid(device, gpu)
                base.require(torch.cuda.get_device_capability(device) == (8, 0), "expected the qualified A100")
                with legacy.cuda_adapter(device):
                    run(args, packages, gpu)
        except BlockingIOError:
            raise SystemExit(75) from None
        except RuntimeError as error:
            if str(error) not in (f"physical GPU {args.gpu} has an active shared lease",
                                  f"physical GPU {args.gpu} has an active compute process"):
                raise
            raise SystemExit(75) from None


if __name__ == "__main__":
    main()
