"""Continue the sealed L813 cohort to L1005 on the existing qualified resources."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

from src.qgeognn_al.active_learning_v2 import sequential_protocol
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from .supervise import CONFIG, CONFIG_PATH, verify_admission


MODULE_PACKAGE = __package__
METHODS = tuple(method["id"] for method in CONFIG["methods"])
WIDTH = len(CONFIG["seeds"])
PHASE_ONE = CONFIG["phase_1"]
PHASE_TWO = CONFIG["phase_2"]
PRIORITY = tuple(PHASE_TWO["resource_priority_methods"])
GIB = 1024 ** 3


def read_json(path):
    return json.loads(path.read_text())


def utc():
    return datetime.now(timezone.utc).isoformat()


def normalize_uuid(value):
    return value.lower().removeprefix("gpu-")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


@contextmanager
def try_lock(path):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def completion_path(root, target, methods):
    if target == PHASE_ONE["terminal_labels"]:
        name = "phase_1_completed.json"
    elif methods == PRIORITY:
        name = "phase_2_priority_four_completed.json"
    else:
        name = "phase_2_completed.json"
    return root / name


def registered_counts(target, methods):
    max_rounds = (target - CONFIG["common_initial_labels"]) // CONFIG["batch_size"]
    scoped = [method for method in CONFIG["methods"] if method["id"] in methods]
    main = WIDTH * sum((target - method["start_labels"]) // CONFIG["batch_size"] for method in scoped)
    aux = WIDTH * sum(
        (target - method["start_labels"]) // CONFIG["batch_size"] * method["auxiliary_fits_per_new_batch"]
        for method in scoped
    )
    return max_rounds, main, aux


def completion_check(root, target, methods):
    path = completion_path(root, target, methods)
    receipt = read_json(path)
    round_number, main, aux = registered_counts(target, methods)
    routes = {f"{method}-{seed}" for method in methods for seed in CONFIG["seeds"]}
    terminals = receipt["terminal_fit_receipts_sha256"]
    require(
        (receipt["target"], receipt["trajectories"], receipt["main_fits"], receipt["auxiliary_fits"],
         receipt["test_truth_access_count"]) == (target, len(routes), main, aux, 0)
        and set(terminals) == routes,
        f"L{target} completion does not match the authorized cohort",
    )
    for route, expected in terminals.items():
        method, seed = route.rsplit("-", 1)
        directory = root / "rounds" / route / f"round_{round_number:02d}"
        terminal_path = directory / "fit_receipt.json"
        terminal = read_json(terminal_path)
        require(
            sha256_file(terminal_path) == expected
            and (terminal["method"], terminal["seed"], terminal["active_labels"], terminal["test_truth_access_count"])
                == (method, int(seed), target, 0)
            and (target != PHASE_TWO["terminal_labels"] or not (directory / "selection_receipt.json").exists()),
            f"sealed L{target} terminal fit changed: {route}",
        )
    return path


def read_report_seal(directory, completion, target, methods):
    seal = read_json(directory / "handoff_report_receipt.json")
    paths = {name: (directory / name).resolve() for name in seal["artifacts"]}
    require(all(path.is_relative_to(directory.resolve()) for path in paths.values()),
            "sealed report artifact escapes its directory")
    lookups = {name: sha256_file(path) for name, path in paths.items()}
    require(
        seal["terminal_labels"] == target
        and seal["terminal_methods"] == list(methods)
        and seal["completion_sha256"] == sha256_file(completion)
        and seal["frozen_config_sha256"] == sha256_file(CONFIG_PATH)
        and seal["artifacts"] == lookups
        and "summary/phase_1_review.json" in lookups
        and "mechanisms/mechanism_receipt.json" in lookups
        and "phase_integrity.json" in lookups and "compute_snapshot.json" in lookups,
        f"sealed L{target} analysis changed",
    )
    return seal


def run_report(module, root, target, workdir, log, *options):
    environment = {**os.environ, "MPLCONFIGDIR": str(workdir / "matplotlib")}
    command = [sys.executable, "-m", f"{MODULE_PACKAGE}.{module}", "--run-root", str(root),
               "--output", str(target), *options]
    with log.open("w") as stream:
        subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True)


def write_human_reports(summary, mechanisms, completion, output):
    if not Path(__file__).with_name("write_reports.py").is_file():
        return {"state": "GENERATOR_UNAVAILABLE"}
    with (output.parent / "write_reports.log").open("w") as log:
        result = subprocess.run([
            sys.executable, "-m", f"{MODULE_PACKAGE}.write_reports",
            "--summary", str(summary), "--mechanisms", str(mechanisms),
            "--completion", str(completion), "--output", str(output),
        ], stdout=log, stderr=subprocess.STDOUT, check=False)
    return {"state": "COMPLETE" if result.returncode == 0 else "GENERATOR_FAILED",
            "exit_code": result.returncode}


def prepare_reports(root, control, target, methods):
    completion = completion_check(root, target, methods)
    destination = control / f"sealed_L{target}"
    if destination.is_dir():
        read_report_seal(destination, completion, target, methods)
        return destination
    pending = control / f".L{target}-report-{uuid4().hex}"
    pending.mkdir()
    summary, mechanisms = pending / "summary", pending / "mechanisms"
    run_report("summarize", root, summary, pending, pending / "summarize.log")
    run_report("analyze_mechanisms", root, mechanisms, pending, pending / "analyze_mechanisms.log")
    active_scope_options = ("--priority-four",) if methods == PRIORITY else ()
    integrity_path = pending / "phase_integrity.json"
    run_report("phase_integrity", root, integrity_path, pending, pending / "phase_integrity.log",
               "--target", str(target), *active_scope_options)
    compute_path = pending / "compute_snapshot.json"
    run_report("compute_snapshot", root, compute_path, pending, pending / "compute_snapshot.log",
               "--through", str(target))
    phase_one_digest = sha256_file(root / "phase_1_completed.json")
    review = read_json(summary / "phase_1_review.json")
    mechanism = read_json(mechanisms / "mechanism_receipt.json")
    integrity = read_json(integrity_path)
    compute = read_json(compute_path)
    config_sha = sha256_file(CONFIG_PATH)
    _, scoped_main, auxiliary = registered_counts(target, methods)
    require(
        (integrity["status"], integrity["target"], integrity["main_fits"], integrity["auxiliary_fits"],
         integrity["ordered_transitions"], integrity["trajectories"], integrity["completion_sha256"],
         integrity["test_truth_access_count"])
        == ("PASS", target, scoped_main, auxiliary, scoped_main, WIDTH * len(methods), sha256_file(completion), 0),
        "ordered phase integrity does not match the registered cohort",
    )
    main = scoped_main
    if methods == PRIORITY:
        _, priority_first_main, _ = registered_counts(PHASE_ONE["terminal_labels"], PRIORITY)
        main += PHASE_ONE["new_main_fit_limit"] - priority_first_main
    require(
        (review["decision"], review["phase_1_completed_sha256"], review["frozen_config_sha256"],
         review["test_truth_access_count"], review["validation_rows"])
        == ("CONTINUE_TO_L1005", phase_one_digest, config_sha, 0, main + 105),
        "validation review does not match this complete cohort",
    )
    require(
        mechanism["frozen_config_sha256"] == config_sha
        and all(mechanism[key] == 0 for key in ("fits", "new_label_reveals", "test_truth_access_count"))
        and mechanism["counts"]["round_coverage"] == main + WIDTH * len(METHODS)
        and all(sha256_file(mechanisms / name) == value for name, value in mechanism["artifacts_sha256"].items()),
        "mechanism audit does not match this complete cohort",
    )
    require(
        compute["labels_through"] == target and compute["frozen_config_sha256"] == config_sha
        and compute["counts"] == {"main_fits": main, "auxiliary_fits": auxiliary,
                                  "reused_start_fits": WIDTH * len(METHODS)},
        "compute snapshot does not match scientific fit accounting",
    )
    for file, column, expected in (
        (summary / "per_round.csv", "new_main_fits", main),
        (summary / "batches.csv", "new_auxiliary_fits", auxiliary),
    ):
        with file.open(newline="") as stream:
            computed = sum(int(row[column]) for row in csv.DictReader(stream))
        require(computed == expected, f"fit accounting differs in {file.name}")
    reports = pending / "reports"
    human = write_human_reports(summary, mechanisms, completion, reports)
    sections = [summary, mechanisms]
    if human["state"] == "COMPLETE":
        sections.append(reports)
    checksums = {
        path.relative_to(pending).as_posix(): sha256_file(path)
        for section in sections
        for path in sorted(section.rglob("*"))
        if path.is_file()
    }
    checksums.update({path.name: sha256_file(path) for path in (integrity_path, compute_path)})
    atomic_json(pending / "handoff_report_receipt.json", {
        "terminal_labels": target,
        "terminal_methods": list(methods),
        "completion_sha256": sha256_file(completion),
        "frozen_config_sha256": config_sha,
        "artifacts": checksums,
        "human_reports": human,
        "test_truth_access_count": 0,
    })
    pending.rename(destination)
    read_report_seal(destination, completion, target, methods)
    return destination


def nvml_rows(query):
    result = subprocess.check_output(["nvidia-smi", *query, "--format=csv,noheader,nounits"], text=True)
    return [[value.strip() for value in row] for row in csv.reader(result.splitlines()) if row]


def directory_bytes(root):
    seen = set()
    size = 0
    for path in root.rglob("*"):
        if path.is_file() and not path.is_symlink():
            info = path.stat()
            key = (info.st_dev, info.st_ino)
            if key not in seen:
                size += info.st_size
                seen.add(key)
    return size


def verify_phase_resources(args):
    queue = read_json(args.output / "queue_contract.json")
    stage_a_path = args.stage_a / "queue_contract.json"
    stage_a = read_json(stage_a_path)
    preferred = CONFIG["cuda"]
    expected_uuid = normalize_uuid(preferred["preferred_uuid"])
    require(
        queue["frozen_config_sha256"] == sha256_file(CONFIG_PATH)
        and queue["source_stage_a_queue_sha256"] == sha256_file(stage_a_path)
        and queue["gpu_model"] == stage_a["gpu"] == preferred["preferred_model"]
        and normalize_uuid(queue["gpu_uuid"]) == normalize_uuid(stage_a["gpu_uuid"]) == expected_uuid
        and queue["packages"] == stage_a["packages"] == sequential_protocol.package_versions()
        and queue["test_truth_access_count"] == 0,
        "worker contract, A100 receipt or current software environment differs",
    )
    devices = {int(index): (uuid, name, int(memory))
               for index, uuid, name, memory in nvml_rows(["--query-gpu=index,uuid,name,memory.total"])}
    uuid, name, memory = devices.get(args.gpu, ("", "", 0))
    require(
        normalize_uuid(uuid) == expected_uuid and name == preferred["preferred_model"] and memory >= 79 * 1024,
        "the original physical A100 is unavailable or its visible GPU memory differs",
    )
    physical_lock = args.lease_root / f"physical-gpu-{args.gpu}.lock"
    require(physical_lock.is_file() and os.access(physical_lock, os.R_OK),
            "the shared PureLLM physical GPU lease is unavailable")
    require(args.output.stat().st_dev == args.stage_a.stat().st_dev and os.access(args.output, os.W_OK),
            "the V3 trajectory directory is not writable on the existing archive storage")
    busy = [row for row in nvml_rows(["--query-compute-apps=gpu_uuid,pid,used_gpu_memory"])
            if normalize_uuid(row[0]) == expected_uuid]
    round_bytes = directory_bytes(args.output / "rounds")
    require(round_bytes > 0, "no measured Phase 1 trajectory storage")
    free = shutil.disk_usage(args.output).free
    # Use twice the observed average per-fit footprint, plus working room for the reports.
    phase_one_fits = PHASE_ONE["new_main_fit_limit"] + PHASE_ONE["new_auxiliary_fit_limit"]
    full_fits = PHASE_TWO["new_main_fit_limit"] + PHASE_TWO["new_auxiliary_fit_limit"]
    priority_fits = WIDTH * len(PRIORITY) * 6 + PHASE_TWO["new_auxiliary_fit_limit"]
    full_bytes = args.reserve_gib * GIB + 2 * round_bytes * full_fits // phase_one_fits
    priority_bytes = args.reserve_gib * GIB + 2 * round_bytes * priority_fits // phase_one_fits
    if args.priority_four:
        methods, reason = PRIORITY, args.resource_limit_reason
    elif free >= full_bytes:
        methods, reason = METHODS, "existing GPU and storage support the complete six-method cohort"
    else:
        methods, reason = PRIORITY, "measured archive capacity supports only the four prioritized methods"
    require(free >= (priority_bytes if methods == PRIORITY else full_bytes),
            "existing archive has insufficient free space for the requested cohort")
    return methods, {
        "reason": reason, "gpu_uuid": uuid, "gpu_model": name, "total_gpu_memory_mib": memory,
        "active_compute_contexts_at_check": len(busy), "shared_lease_file": str(physical_lock),
        "phase_1_round_bytes": round_bytes, "available_archive_bytes": free,
        "full_required_archive_bytes": full_bytes, "priority_four_required_archive_bytes": priority_bytes,
        "remaining_platform_lease_hours": None, "additional_rentals_or_orders": 0,
        "resource_observed_utc": utc(),
    }


def wait_for_first(args, status):
    completion = completion_path(args.output, PHASE_ONE["terminal_labels"], METHODS)
    supervisor_status = args.phase_one_control / "supervisor.json"
    supervisor_lock = args.phase_one_control / "supervisor.lock"
    while True:
        if completion.is_file():
            with try_lock(supervisor_lock) as idle:
                if idle:
                    completion_check(args.output, PHASE_ONE["terminal_labels"], METHODS)
                    return
        elif supervisor_status.is_file():
            current = read_json(supervisor_status)
            require(current["target"] == PHASE_ONE["terminal_labels"], "Phase 1 control belongs to another phase")
            if current["state"].startswith("FAILED") or current["state"] == "COMPLETE":
                if completion.is_file():
                    continue
                raise RuntimeError(f"Phase 1 supervisor entered {current['state']} without a completion receipt")
            if supervisor_lock.is_file():
                with try_lock(supervisor_lock) as idle:
                    require(not idle or completion.is_file(),
                            "Phase 1 supervisor stopped before writing the scientific completion receipt")
        status("WAITING_FOR_L813")
        time.sleep(args.poll_seconds)


def launch_phase_two(args, review, methods):
    program = [
        sys.executable, "-m", f"{MODULE_PACKAGE}.supervise",
        "--admission", str(args.admission), "--control", str(args.phase_two_control),
        "--anchor-root", str(args.anchor_root), "--stage-a", str(args.stage_a),
        "--lease-root", str(args.lease_root), "--output", str(args.output),
        "--gpu", str(args.gpu), "--target", str(PHASE_TWO["terminal_labels"]),
        "--phase-one-review", str(review), "--chunk-size", str(args.chunk_size),
        "--poll-seconds", str(args.poll_seconds), "--wait-seconds", str(args.wait_seconds),
    ]
    if methods == PRIORITY:
        program.append("--priority-four")
    with (args.control / "phase_2_supervisor.log").open("a") as log:
        return subprocess.run(program, stdout=log, stderr=subprocess.STDOUT, check=False).returncode


def watch_existing_phase_two(args, complete, status):
    """Attach to an already running original supervisor after a handoff restart."""
    lock = args.phase_two_control / "supervisor.lock"
    metadata = args.phase_two_control / "supervisor.json"
    while lock.is_file() and not complete.is_file():
        with try_lock(lock) as idle:
            if idle:
                if metadata.is_file():
                    current = read_json(metadata)
                    require(current["target"] == PHASE_TWO["terminal_labels"],
                            "the Phase 2 control belongs to another phase")
                    require(not current["state"].startswith("FAILED"),
                            "the Phase 2 supervisor recorded a failure")
                    require(current["state"] != "COMPLETE",
                            "Phase 2 supervisor reports success without a scientific completion receipt")
                return
        status("FOLLOWING_EXISTING_L1005")
        time.sleep(args.poll_seconds)


def run(args):
    verify_admission(args.admission)
    args.control.mkdir(parents=True, exist_ok=True)

    def status(state, **fields):
        atomic_json(args.control / "handoff_status.json", {
            "state": state, "utc": utc(), "pid": os.getpid(), **fields,
        })

    with try_lock(args.control / "handoff.lock") as owner:
        require(owner, "another V3 phase handoff owns this control directory")
        try:
            wait_for_first(args, status)
            status("AUDITING_L813")
            early = prepare_reports(args.output, args.control, PHASE_ONE["terminal_labels"], METHODS)
            review = early / "summary" / "phase_1_review.json"
            scope_path = args.control / "phase_2_plan.json"
            if scope_path.is_file():
                saved = read_json(scope_path)
                methods = tuple(saved["methods"])
                require(methods in (METHODS, PRIORITY)
                        and saved["phase_1_review_sha256"] == sha256_file(review)
                        and saved["output"] == str(args.output)
                        and saved["phase_2_control"] == str(args.phase_two_control),
                        "Phase 2 must resume the already recorded cohort and evidence")
            else:
                methods, resources = verify_phase_resources(args)
                atomic_json(scope_path, {
                    "phase_1_review_sha256": sha256_file(review), "methods": list(methods),
                    "output": str(args.output), "phase_2_control": str(args.phase_two_control),
                    "resources": resources,
                })
            target = PHASE_TWO["terminal_labels"]
            complete = completion_path(args.output, target, methods)
            watch_existing_phase_two(args, complete, status)
            if not complete.is_file():
                # A saved plan fixes the cohort. Recheck present resources before a resumed launch.
                prior = read_json(scope_path)["resources"]
                if methods == PRIORITY:
                    args.priority_four, args.resource_limit_reason = True, prior["reason"]
                current_methods, evidence = verify_phase_resources(args)
                require(current_methods == methods, "existing resources no longer support the recorded Phase 2 cohort")
                status("SUPERVISING_L1005", methods=list(methods), resources=evidence)
                worker_exit = launch_phase_two(args, review, methods)
                if worker_exit and not complete.is_file():
                    raise RuntimeError(f"Phase 2 supervisor exited {worker_exit} before scientific completion")
            status("AUDITING_L1005", methods=list(methods))
            final = prepare_reports(args.output, args.control, target, methods)
            status("COMPLETE" if methods == METHODS else "PRIORITY_FOUR_COMPLETE",
                   phase_1_report=str(early), phase_2_report=str(final), methods=list(methods),
                   phase_2_completion_sha256=sha256_file(complete))
        except Exception as error:
            status("STOPPED_REVIEW_REQUIRED", error=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = ("admission", "phase-one-control", "phase-two-control", "control", "anchor-root",
             "stage-a", "lease-root", "output")
    for name in paths:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--wait-seconds", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=7)
    parser.add_argument("--reserve-gib", type=int, default=1)
    parser.add_argument("--priority-four", action="store_true")
    parser.add_argument("--resource-limit-reason")
    args = parser.parse_args()
    for name in paths:
        field = name.replace("-", "_")
        setattr(args, field, getattr(args, field).resolve())
    locations = (args.control, args.phase_one_control, args.phase_two_control, args.output)
    if (
        args.chunk_size < 1 or args.poll_seconds < 1 or args.wait_seconds < 0 or args.reserve_gib < 1
        or any(a.is_relative_to(b) for a in locations for b in locations if a != b)
        or len(set(locations)) != len(locations)
        or not args.phase_one_control.is_dir()
        or (args.priority_four and not args.resource_limit_reason)
    ):
        parser.error("phase controls must be separate; a four-method run requires a recorded resource limit")
    run(args)


if __name__ == "__main__":
    main()
