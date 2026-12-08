"""Resume P1 or H1 from a frozen A7 state, with real QGeoGNN refits."""

import argparse
from dataclasses import replace
import fcntl
from json import loads
import os
from pathlib import Path
import time

import torch

from research.llm_numerical_overnight_20261205 import task_d as source
from research.llm_numerical_revision_stagewise_20261206.continuation import assess
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import FrozenState
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.response_schema import parse_response

from ..device_records import seal_device_contract, seal_refit_device
from ..provider_jobs import canonical_bytes, load_envelope
from . import protocol


SEEDS = source.SEEDS
TARGETS = (653, 813)
sha, once, read = source.sha256_file, source.once, source.read
_ARCHIVED_PLAN_HASHES = {
    "agent-formal-P1-12203-r2-plan": "01f36bfcab70a9682bb58927565bcd3635cc9df5d8fe47c18fee803527b76be1",
}


def _job(output, stage, phase, *, repair=None):
    binding = stage.binding
    name = f"agent-formal-{binding['arm']}-{binding['seed']}-r{binding['round']}-{phase}"
    if repair is not None:
        name += "-repair"
    path = output / "outbox" / name / "request.json"
    once(path, {"job_id": name, "kind": "formal", "attempt": int(repair is not None),
                "binding": binding, "messages": stage.messages if repair is None else repair})
    return path


def _response(path, route):
    reply = source._response(path.parent, path, path.parent.name)
    if reply is None:
        return None, None, "WAITING_FOR_REPLY"
    identity = reply.get("model_identity") or {}
    if (reply.get("status") != "completed" or reply.get("model") not in source.MODEL
            or not reply.get("response_id") or reply.get("wire_mode") != route["wire_mode"]
            or reply.get("key_slot") != route["key_slot"]
            or identity.get("reported_reasoning_effort") != "xhigh"):
        return None, None, "UNAVAILABLE"
    recovered = path.with_name("reconciled_provider_reply.json")
    return reply, recovered if recovered.is_file() else path.with_name("provider_reply.json"), None


def _resume_p1_planning(output, scientific, planning, route):
    """Reuse the exact paid wire serialization when reconstructed JSON objects agree."""
    binding = planning.binding
    job = f"agent-formal-P1-{binding['seed']}-r{binding['round']}-plan"
    path = output / "outbox" / job / "request.json"
    if not path.is_file():
        return planning
    frozen_bytes = path.read_bytes()
    frozen, _, packet, request_sha = load_envelope(job, frozen_bytes, canonical=True)
    if job in _ARCHIVED_PLAN_HASHES and request_sha != _ARCHIVED_PLAN_HASHES[job]:
        raise ValueError("P1 plan differs from the independently verified request")
    if frozen["messages"] == planning.messages and frozen["binding"] == binding:
        return planning
    if (frozen["messages"][0] != planning.messages[0]
            or digest(packet) != digest(parse_response(planning.messages[1]["content"]))):
        raise ValueError("rebuilt P1 plan changed the prompt or scientific packet")
    messages = [scientific.messages[0], frozen["messages"][1]]
    original = replace(scientific, messages=messages,
                       binding={**scientific.binding, "base_messages_sha256": digest(messages)})
    restored = protocol.planning_stage(original)
    envelope = {**frozen, "binding": restored.binding, "messages": restored.messages}
    if canonical_bytes(envelope) != frozen_bytes:
        raise ValueError("rebuilt P1 plan changed its scientific lineage")
    reply, reply_path, status = _response(path, route)
    if status or reply.get("request_sha256") != request_sha:
        raise ValueError("P1 wire replay requires a qualified reply to the exact frozen plan")
    once(path.with_name("scientific_wire_replay.json"), {
        "job_id": job, "request_sha256": request_sha, "provider_reply_sha256": sha(reply_path),
        "canonical_packet_sha256": digest(packet), "test_truth_access_count": 0,
    })
    return restored


def _planning_result(output, stage, path, route):
    reply, receipt_path, status = _response(path, route)
    if status:
        return None, None, status
    try:
        plan = protocol.assess_plan(stage, reply.get("text", ""))
    except (ValueError, source.llm.ResponseFormatError) as error:
        once(path.with_name("validation.json"), {"valid": False, "error": str(error)})
        instruction = {"role": "user", "content": f"Return a complete corrected planning object. Validation: {error}"}
        repair = _job(output, stage, "plan", repair=[*stage.messages, instruction])
        reply, receipt_path, status = _response(repair, route)
        if status:
            return None, None, status
        try:
            plan = protocol.assess_plan(stage, reply.get("text", ""))
        except (ValueError, source.llm.ResponseFormatError) as second:
            once(repair.with_name("validation.json"), {"valid": False, "error": str(second)})
            return None, None, "INVALID_AFTER_REPAIR"
    receipt_sha = sha(receipt_path)
    once(path.with_name("accepted_plan.json"), {"plan": plan, "provider_reply_sha256": receipt_sha,
                                               "source_job_id": receipt_path.parent.name})
    return plan, receipt_sha, None


def _submission_result(output, stage, path, route):
    reply, receipt_path, status = _response(path, route)
    if status:
        return None, None, status
    decision = assess(stage, reply.get("text", ""))
    if not decision.valid:
        once(path.with_name("validation.json"), decision.receipt())
        scope, messages = source.llm.repair_request(stage, decision)
        repair = _job(output, stage, "submit", repair=messages)
        reply, receipt_path, status = _response(repair, route)
        if status:
            return None, None, status
        decision = assess(stage, reply.get("text", ""), prior=decision, scope=scope)
        if not decision.valid:
            once(repair.with_name("validation.json"), decision.receipt())
            return None, None, "INVALID_AFTER_REPAIR"
    receipt = {**decision.receipt(), "provider_reply_sha256": sha(receipt_path),
               **{key: reply.get(key) for key in ("job_id", "response_id", "request_sha256", "model", "usage",
                                                   "wire_mode", "key_slot")}}
    once(path.with_name("accepted_proposal.json"), receipt)
    return decision, receipt, None


def stage_calls(output, scientific, route, *, method="P1", quantitative_state=None, stage_only=False):
    """Stage or resolve two logical calls without touching a label store or GPU."""
    planning = protocol.planning_stage(scientific, method=method, quantitative_state=quantitative_state)
    if method == "P1" and not stage_only:
        planning = _resume_p1_planning(output, scientific, planning, route)
    plan_path = _job(output, planning, "plan")
    if stage_only:
        return None, None, None, "PLAN_STAGED"
    plan, plan_sha, status = _planning_result(output, planning, plan_path, route)
    if status:
        return None, None, None, f"PLAN_{status}"
    submission = protocol.submission_stage(planning, plan, planning_reply_sha256=plan_sha)
    path = _job(output, submission, "submit")
    decision, receipt, status = _submission_result(output, submission, path, route)
    return submission, decision, receipt, f"SUBMIT_{status}" if status else None


def advance_round(state, data_root, stage, fit, decision, receipt):
    """Freeze selected IDs, reveal exactly those labels, refit and persist M2 and feedback."""
    outgoing = state.directory
    executed, memory = source._finalize(state, stage, fit, decision, receipt)
    selection = state.select(fit)
    if selection["outgoing_ids"] != executed["final_ids"]:
        raise RuntimeError("selection order changed after validation")
    state.reveal_next(selection)
    next_fit = state.fit_current()
    once(state.directory / "memory.json", memory)
    previous = FrozenState(**read(outgoing / "llm_state.json"))
    feedback = source._feedback(state, stage, decision, executed["final_ids"])
    once(state.directory / "observed_feedback.json", feedback)
    if not (state.directory / "llm_state.json").is_file():
        source._update_state(state, data_root, previous, next_fit, feedback)
    return next_fit


def run_step(args, state, fit, route, *, quantitative_state_builder=None):
    scientific = source._stage_state(state, args.data_root, fit)
    if state.round == 0:
        from .archive_stage import bind_l333

        scientific = bind_l333(scientific, args.source, state.seed)
    quantitative = None
    if quantitative_state_builder:
        if state.round == 0:
            from .archive_stage import h1_anchor_state

            quantitative, _ = h1_anchor_state(
                args.output, state.seed, scientific, state.context.preprocessing["target_scales"],
            )
        else:
            plan_path = args.output / "outbox" / f"agent-formal-H1-{state.seed}-r{state.round}-plan" / "request.json"
            if plan_path.is_file():
                frozen_wire = loads(read(plan_path)["messages"][1]["content"])
                quantitative = frozen_wire["quantitative_learning_state"]
            else:
                quantitative = quantitative_state_builder(state, fit, scientific)
    result = stage_calls(args.output, scientific, route, method=args.method, quantitative_state=quantitative,
                         stage_only=args.mode == "stage")
    submission, decision, receipt, status = result
    if status:
        return status
    target = state.root / f"round_{state.round + 1:02d}" / "fit_receipt.json"
    new_fit = not target.is_file()
    advance_round(state, args.data_root, submission, fit, decision, receipt)
    if new_fit:
        seal_refit_device(args.output, target, args.method, state.seed, state.round,
                          args.lease_root.name, args.hardware_parity)
    return "SEALED"


def qualification(args, packages, gpu):
    route_path = args.source / "qualification_release.json"
    source_path = args.source / "contract.json"
    route, contract = read(route_path), read(source_path)
    if (route["status"] != "PASS" or route["wire_mode"] != "responses_stream"
            or contract["qualification_sha256"] != sha(route_path) or contract["test_truth_access_count"] != 0
            or contract["training_source"] != source.seq.code_hashes() or contract["packages"] != packages):
        raise RuntimeError("Task D route or frozen training software cannot be matched")
    if (contract["gpu_uuid"] != gpu and (args.hardware_parity is None or not _parity_ok(args, gpu, contract))):
        raise RuntimeError("an alternate physical GPU requires same-anchor hardware parity")
    names = {name: sha(Path(source.__file__).with_name(name)) for name in
             ("llm_protocol.py", "SCIENTIFIC_PROMPT.md", "fusion.py", "task_d.py")}
    if route["code"] != names or contract["code"] != names:
        raise RuntimeError("installed Task D protocol does not match its archive")
    stage_path = args.stage_a / "queue_contract.json"
    stage_record = read(stage_path)
    source.v3.verify_frozen_config(stage_record)
    method_code = {path.name: sha(path) for path in (Path(__file__), Path(protocol.__file__), protocol.PROMPT)}
    seal_device_contract(args.output, f"contract_{args.method}.json", {
        "method": args.method, "seed_cohort": list(SEEDS), "gpu_uuid": gpu, "packages": packages,
        "budgets": list(range(333, 814, 32)), "source_contract_sha256": sha(source_path),
        "qualification_sha256": sha(route_path), "source_stage_a_sha256": sha(stage_path),
        "hardware_parity_sha256": sha(args.hardware_parity) if args.hardware_parity else None,
        "prompt_version": protocol.VERSION, "code": method_code, "test_truth_access_count": 0,
    }, operational_file=Path(__file__).name)
    return stage_record, route


def _parity_ok(args, gpu, contract):
    parity = read(args.hardware_parity)
    if not (parity.get("status") == "PASS" and parity.get("reference_gpu_uuid") == contract["gpu_uuid"]
            and parity.get("gpu_uuid") == gpu and parity.get("seeds") == list(SEEDS)
            and parity.get("passed_seeds") == list(SEEDS)
            and parity.get("source_contract_sha256") == sha(args.source / "contract.json")
            and parity.get("training_source") == contract["training_source"]
            and parity.get("test_truth_access_count") == 0):
        return False
    for seed in SEEDS:
        path = args.hardware_parity.parent / f"seed_{seed}" / "seed_parity.json"
        if not path.is_file() or sha(path) != parity["per_seed_receipts_sha256"][str(seed)] or not read(path)["seed_pass"]:
            return False
    return True


def make_state(args, seed, stage_record):
    context = source.seq.SequentialSeedContext(seed, source.admission.formal_partition(seed),
                                               args.output / "contexts" / str(seed), source.PREREG)
    admitted = source.v4.admit_origin(args, context, "common", 0, stage_record)
    original = args.source / "phase_D" / "rounds" / f"B-{seed}" / "round_00"
    archive = read(original / "fit_receipt.json")
    snapshot = read(original / "llm_state.json")
    if (archive["fit"]["checkpoint_sha256"] != admitted["fit"]["checkpoint_sha256"]
            or snapshot["checkpoint"] != admitted["fit"]["checkpoint_sha256"]
            or snapshot["seed"] != seed or snapshot["round"] != 0
            or archive["labeled_ids_hash"] != source.stable_hash(context.ids(admitted["labeled"]))
            or archive["pool_ids_hash"] != source.stable_hash(context.ids(admitted["pool"]))):
        raise RuntimeError(f"seed {seed}: common L333 fit, archive and A7 snapshot disagree")
    root = args.output / "trajectories" / f"{args.method}-{seed}"
    state = source.ScientificTrajectory(args.method, context, root, args.anchor_root, admitted, 0, {})
    once(state.directory / "llm_state.json", snapshot)
    return state


def run(args, packages, gpu):
    quantitative_builder = None
    if args.method == "H1":
        from ..track_c_quantitative_feedback.integration import build_for_stage

        quantitative_builder = build_for_stage
    stage_record, route = qualification(args, packages, gpu)
    statuses = {}
    for seed in args.seeds:
        if time.time() + (150 if args.mode == "advance" else 0) >= args.deadline_unix:
            statuses[str(seed)] = "PAUSED_FOR_DEADLINE"
            continue
        state = make_state(args, seed, stage_record)
        state.restore(args.round)
        if state.round != args.round:
            statuses[str(seed)] = "WAITING_FOR_PRIOR_ROUND"
        elif args.round and not (state.directory / "llm_state.json").is_file():
            if args.mode == "stage":
                statuses[str(seed)] = "WAITING_FOR_ROUND_RECOVERY"
            else:
                previous = make_state(args, seed, stage_record)
                previous.restore(args.round - 1)
                fit = previous.fit_current()
                status = run_step(args, previous, fit, route, quantitative_state_builder=quantitative_builder)
                statuses[str(seed)] = "ROUND_RECOVERED" if status == "SEALED" else status
        else:
            fit = state.fit_current()
            statuses[str(seed)] = run_step(args, state, fit, route, quantitative_state_builder=quantitative_builder)
        print(f"{args.method} seed {seed} L{333 + 32 * args.round}: {statuses[str(seed)]}", flush=True)
    source.atomic_json(args.output / f"status_{args.method}_{args.round:02d}.json", {
        "method": args.method, "round": args.round, "seed_status": statuses, "target": args.target,
        "planned_seeds": list(SEEDS), "test_truth_access_count": 0,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "source", "data-root", "anchor-root", "stage-a", "lease-root"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--hardware-parity", type=Path)
    parser.add_argument("--method", choices=("P1", "H1"), required=True)
    parser.add_argument("--mode", choices=("stage", "advance"), required=True)
    parser.add_argument("--round", type=int, choices=range(15), required=True)
    parser.add_argument("--target", type=int, choices=TARGETS, default=653)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--deadline-unix", type=int, required=True)
    args = parser.parse_args()
    if args.round >= (args.target - 333) // 32 or len(set(args.seeds)) != len(args.seeds):
        parser.error("round must precede the target and seeds must be unique")
    if args.output.is_relative_to(args.source) or args.source.is_relative_to(args.output):
        parser.error("new outputs and historical Task D must be disjoint")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cuda = source.cuda
    gpu = cuda.bind_cuda_before_runtime(args.gpu)
    if args.lease_root.name != gpu:
        parser.error("lease path must match the actual hardware UUID")
    source.check_inputs()
    args.output.mkdir(parents=True, exist_ok=True)
    legacy = cuda.legacy_adapter()
    with (args.output / f".{args.method}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with cuda.physical_gpu_lease(args.lease_root, args.gpu):
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, gpu)
            if torch.cuda.get_device_capability(device) != (8, 0):
                raise RuntimeError("the frozen training contract expects an A100")
            with legacy.cuda_adapter(device):
                run(args, packages, gpu)


if __name__ == "__main__":
    main()
