"""Resume Task D's scientific trajectory and branch at its actual L525 fits."""

import argparse
from dataclasses import replace
import fcntl
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import torch

from research.llm_numerical_overnight_20261205 import resume_task_d as resume
from research.llm_numerical_overnight_20261205 import task_d as original
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import FrozenState

cuda, seq, v3, v4 = original.cuda, original.seq, original.v3, original.v4
llm, once, read, sha = original.llm, original.once, original.read, original.sha256_file
SEEDS = original.SEEDS
INITIAL, SPLIT, TERMINAL = 3, 6, 10
METHOD = original.ARMS["B"]
BUDGETS = tuple(range(333, 654, 32))
MISSING_REPAIR_BINDING = [{"code": "format_error", "path": "",
                           "detail": "patch does not match this repair request"}]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def qualification(args, packages, gpu, *, publish=True):
    source_path = args.source / "contract.json"
    route_path = args.source / "qualification_release.json"
    contract, route = read(source_path), read(route_path)
    code = {name: sha(Path(original.__file__).with_name(name)) for name in
            ("llm_protocol.py", "SCIENTIFIC_PROMPT.md", "fusion.py", "task_d.py")}
    require(contract["arms"] == original.ARMS and contract["seeds"] == list(SEEDS)
            and contract["budgets"] == list(BUDGETS[:INITIAL + 1])
            and contract["gpu_uuid"] == gpu and contract["packages"] == packages
            and contract["code"] == route["code"] == code
            and contract["training_source"] == seq.code_hashes()
            and contract["qualification_sha256"] == sha(route_path)
            and contract["test_truth_access_count"] == 0 and route["status"] == "PASS"
            and route["wire_mode"] == "responses_stream"
            and read(args.source / "status.json")["status"] == "COMPLETE",
            "A1 requires the complete original Task D on its unchanged physical GPU and software")
    stage_path = args.stage_a / "queue_contract.json"
    stage = read(stage_path)
    v3.verify_frozen_config(stage)
    record = {"seeds": list(SEEDS), "budgets": list(BUDGETS),
              "initial_round": INITIAL, "split_round": SPLIT, "terminal_round": TERMINAL,
              "gpu_uuid": gpu, "packages": packages, "source_task_d": str(args.source),
              "source_task_d_contract_sha256": sha(source_path),
              "source_stage_a_contract_sha256": sha(stage_path),
              "qualification_sha256": sha(route_path), "route_key_slot": route["key_slot"],
              "route_wire_mode": route["wire_mode"], "main_fit_caps": {"A1": 35, "A2": 20},
              "accepted_llm_cap": 35, "gradient_bank_cap": 20, "test_truth_access_count": 0}
    if publish:
        once(args.output / "contract.json", record)
        once(args.output / "qualification_release.json", route)
    return stage, route


def read_origin(args, context, stage):
    root = args.source / "phase_D" / "rounds" / f"B-{context.seed}"
    common = v4.admit_origin(args, context, "common", 0, stage)
    source = read(root / "source.json")
    require(source["context_hash"] == original.stable_hash(context.context_contract)
            and source["training"] == context.training_config(0)
            and source["target_scales"] == context.preprocessing["target_scales"]
            and source["checkpoint_sha256"] == common["fit"]["checkpoint_sha256"]
            and source["source_receipt_sha256"] == common["source_receipt_sha256"],
            f"{root}: source state differs from the admitted L333")
    labeled, pool = common["labeled"], common["pool"]
    ids = context.data.sample_id.astype(str).to_numpy()
    receipt_hashes = []
    previous = []
    for index in range(INITIAL + 1):
        path = root / f"round_{index:02d}"
        fit_path = path / "fit_receipt.json"
        fit = read(fit_path)
        identity = {"seed": context.seed, "method": METHOD, "round": index,
                    "active_labels": BUDGETS[index], "test_truth_access_count": 0}
        require(all(fit.get(k) == value for k, value in identity.items())
                and fit["labeled_ids_hash"] == original.stable_hash(context.ids(labeled))
                and fit["pool_ids_hash"] == original.stable_hash(context.ids(pool))
                and fit["reused_stage_a"] is (index == 0)
                and all(fit["fit"][field] == common["fit"][field]
                        for field in ("initialization_seed", "initialization_hash"))
                and fit["validation"]["all_outputs_finite"],
                f"{path}: invalid Task D fit identity")
        v3.verify_files(path, fit["files"])
        require(np.array_equal(labeled, original.phase_integrity.checked_array(path, fit, "labeled_indices"))
                and np.array_equal(pool, original.phase_integrity.checked_array(path, fit, "unlabeled_indices"))
                and np.array_equal(context.roles["validation"],
                                   original.phase_integrity.checked_array(path, fit, "validation_indices")),
                f"{path}: ordered support changed")
        receipt_hashes.append(sha(fit_path))
        if index == INITIAL:
            break
        previous.append((path, fit, labeled, pool))
        labeled, pool, _ = original.phase_integrity.verify_transition(
            path, source, identity, fit_path, labeled, pool, ids, context.roles["validation"])
        choice_path = path / "selection_receipt.json"
        selection = read(choice_path)
        v3.verify_files(path, selection["files"])
        receipt_hashes += [sha(choice_path), sha(path / "reveal_receipt.json")]
    return ({"labeled": labeled, "pool": pool, "checkpoint": path / "model/best.pt",
             "fit": fit["fit"], "origin": "original_task_d_B_L429",
             "source_receipt_sha256": sha(fit_path)}, fit, previous[-1], receipt_hashes)


def build_snapshot(args, state, history_tail, fit, origin_hashes):
    """Recreate the previously unused final scientific snapshot in the new study."""
    root = state.directory
    prev_root, prev_fit, prev_l, prev_u = history_tail
    src = state.admitted["checkpoint"].parents[1]
    paths = {
        "last_state": prev_root / "llm_state.json",
        "last_memory": prev_root / "memory.json",
        "last_proposal": prev_root / "proposal_receipt.json",
        "last_executed": prev_root / "executed_proposal.json",
        "l429_memory": src / "memory.json",
    }
    binding = {"predecessor_sha256": {key: sha(path) for key, path in paths.items()},
               "task_d_receipts_sha256": origin_hashes}
    seal = root / "task_d_snapshot_binding.json"
    if seal.exists():
        expected = read(seal)
        require(binding | {"restored_files_sha256": {name: sha(root / name)
                                                       for name in expected["restored_files_sha256"]}} == expected,
                f"{root}: resumed scientific snapshot changed")
        return
    predecessor = SimpleNamespace(seed=state.seed, round=INITIAL - 1, directory=prev_root,
                                  context=state.context, labeled=prev_l, pool=prev_u)
    prior_stage = original._stage_state(predecessor, args.data_root, prev_fit)
    old_job = f"d-formal-B-{state.seed}-r{INITIAL - 1}"
    old_request = args.source / "outbox" / old_job / "request.json"
    prior_stage = resume.bind_existing_stage(prior_stage, read(old_request), old_job)
    receipt = read(paths["last_proposal"])
    execution = read(paths["last_executed"])
    accepted = read(old_request.with_name("accepted_proposal.json"))
    final = read(prev_root / "selection_receipt.json")["outgoing_ids"]
    final_job = receipt["job_id"]
    require(final_job in (old_job, old_job + "-repair"), "Task D proposal job lineage changed")
    final_dir = args.source / "outbox" / final_job
    reply = original._response(final_dir, final_dir / "request.json", final_job)
    require(receipt == accepted and receipt["valid"] is True
            and receipt["binding_sha256"] == original.digest(prior_stage.binding)
            and reply is not None and reply["response_id"] == receipt["response_id"]
            and reply["request_sha256"] == receipt["request_sha256"]
            and execution["proposal_receipt_sha256"] == sha(paths["last_proposal"])
            and execution["fit_checkpoint_sha256"] == prev_fit["fit"]["checkpoint_sha256"]
            and execution["final_ids"] == receipt["canonical_ids"] == final,
            "Task D's last accepted scientific proposal differs from its frozen B32")
    decision = llm.Decision(**{key: receipt[key] for key in (
        "binding_sha256", "proposal", "plan", "comparisons", "canonical_ids", "errors")})
    memory = read(paths["l429_memory"])
    require(memory == read(prev_root / "next_memory.json")
            == llm.memory_after_final(prior_stage, decision, final),
            "Task D L429 M2 differs from the original accepted proposal")
    once(root / "memory.json", memory)
    feedback = original._feedback(state, prior_stage, decision, final)
    once(root / "observed_feedback.json", feedback)
    if not (root / "llm_state.json").exists():
        previous = FrozenState(**read(paths["last_state"]))
        original._update_state(state, args.data_root, previous, fit, feedback)
    original._stage_state(state, args.data_root, fit)
    once(seal, binding | {"restored_files_sha256": {name: sha(root / name) for name in
                          ("predictions.csv.gz", "fit_audit.json", "llm_state.json",
                           "observed_feedback.json", "memory.json")}})


def prepare_state(args, seed, stage):
    context = seq.SequentialSeedContext(seed, original.admission.formal_partition(seed),
                                       args.output / "contexts" / str(seed), original.PREREG)
    admitted, archived, predecessor, origin_hashes = read_origin(args, context, stage)
    state = original.ScientificTrajectory(METHOD, context, args.output / "pure" / "rounds" / f"B-{seed}",
                                          args.anchor_root, admitted, INITIAL, {})
    fit = state.fit_current()
    source_fit = admitted["checkpoint"].parents[1]
    original.admission._verify_fit(source_fit, context, original.stable_hash(context.context_contract),
                                   state.labeled, state.truth, archived)
    require(fit["fit"] == archived["fit"] and all(
        np.isclose(fit["validation"][key], value, rtol=0, atol=2e-7)
        for key, value in archived["validation"].items()),
        f"seed {seed}: the L429 checkpoint did not reproduce development results on the qualified GPU")
    build_snapshot(args, state, predecessor, fit, origin_hashes)
    return state


def primary_id(seed, index, prefix="a"):
    return f"{prefix}-formal-B-{seed}-r{index}"


def scientific_stage(args, state, fit):
    stage = original._stage_state(state, args.data_root, fit)
    path = args.output / "outbox" / primary_id(state.seed, state.round, getattr(args, "job_prefix", "a")) / "request.json"
    if path.is_file():
        stage = resume.bind_existing_stage(stage, read(path), path.parent.name)
    request = {"job_id": path.parent.name, "kind": "formal", "attempt": 0,
               "binding": stage.binding, "messages": stage.messages}
    once(path, request)
    return stage, path, request


def assess(stage, response, *, prior=None, scope=None):
    result = llm.assess_proposal(stage, response, prior=prior, scope=scope)
    original_errors = result.errors
    operations = []
    patch_response = response
    if scope is not None and scope["mode"] == "patch" and result.errors == MISSING_REPAIR_BINDING:
        decoded = llm.parse_response(response)
        if isinstance(decoded, dict) and "repair_id" not in decoded:
            # The caller has already verified the paid reply against this exact immutable repair request.
            patch_response = {**decoded, "repair_id": scope["repair_id"]}
            result = llm.assess_proposal(stage, patch_response, prior=prior, scope=scope)
            operations.append("missing_repair_id_from_bound_request")
    if scope is not None and result.errors == [resume.SPARSE_PATCH_DIAGNOSTIC]:
        patch = resume._expand_authorized_hypothesis_patch(patch_response, prior, scope)
        if patch is not None:
            result = llm.assess_proposal(stage, patch, prior=prior, scope=scope)
            operations.append("authorized_sparse_hypothesis_patch")
    if resume._bound_feedback(stage, result):
        errors = [error for error in result.errors if error != resume.FEEDBACK_DIAGNOSTIC]
        validation = replace(result.assessment.validation, errors=errors)
        result = replace(result, errors=errors, assessment=replace(result.assessment, validation=validation))
        operations.append("visible_candidate_feedback_mentions")
    if operations:
        return resume.CompatibleDecision(result.binding_sha256, result.proposal, result.plan, result.comparisons,
                                         result.canonical_ids, result.errors, result.assessment, tuple(operations),
                                         tuple(original_errors), original.digest(scope) if scope is not None else None)
    return result


def decision(stage, path, request, route, *, offline_recheck=False):
    def response(job, job_path):
        reply = original._response(job_path.parent, job_path, job["job_id"])
        if reply is None:
            return None, "WAITING_FOR_PROPOSAL"
        identity = reply.get("model_identity") or {}
        valid = (reply.get("status") == "completed" and reply.get("model") in original.MODEL
                 and reply.get("response_id") and reply.get("wire_mode") == route["wire_mode"]
                 and reply.get("key_slot") == route["key_slot"]
                 and identity.get("reported_reasoning_effort") == "xhigh")
        if not valid:
            once(job_path.with_name("unavailable.json"), {"job": job["job_id"],
                 "status": reply.get("status"), "request_sha256": sha(job_path),
                 "reported_reasoning_effort": identity.get("reported_reasoning_effort")})
        return reply, None if valid else "UNAVAILABLE"

    primary, status = response(request, path)
    if status:
        return None, None, status
    attempt = primary
    result = assess(stage, primary.get("text", ""))
    if not result.valid:
        scope, messages = llm.repair_request(stage, result)
        patch = path.parent.with_name(path.parent.name + "-repair") / path.name
        repair = {**request, "job_id": patch.parent.name, "attempt": 1, "messages": messages}
        once(patch, repair)
        attempt, status = response(repair, patch)
        if status:
            return None, None, status
        result = assess(stage, attempt.get("text", ""), prior=result, scope=scope)
    if not result.valid:
        unavailable = path.with_name("unavailable.json")
        failure = {"job": request["job_id"], "errors": result.errors}
        if not unavailable.is_file():
            once(unavailable, failure)
        elif offline_recheck or read(unavailable) != failure:
            once(path.with_name("offline_revalidation.json"), {
                 **failure, "original_failure_sha256": sha(unavailable), "validation": result.receipt()})
        return None, None, "UNAVAILABLE"
    if offline_recheck:
        return result, None, "OFFLINE_VALID"
    receipt = {**result.receipt(), **{key: attempt.get(key) for key in
              ("job_id", "response_id", "request_sha256", "model", "usage", "wire_mode", "key_slot")}}
    once(path.with_name("accepted_proposal.json"), receipt)
    return result, receipt, None


def archive_file(source, destination):
    if destination.exists():
        require(sha(source) == sha(destination), f"sealed handoff artifact changed: {destination}")
        return
    temporary = destination.with_name(f".{destination.name}-{uuid4().hex}")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def seal_split(args, state, fit):
    source, root = state.directory, args.output / "handoffs" / str(state.seed)
    root.mkdir(parents=True, exist_ok=True)
    for name in ("labeled_indices.npy", "unlabeled_indices.npy", "validation_indices.npy",
                 "validation_predictions.npy", "fit_receipt.json", "llm_state.json", "memory.json",
                 "observed_feedback.json", "predictions.csv.gz"):
        archive_file(source / name, root / name)
    archive_file(state.checkpoint(), root / "best.pt")
    frozen = read(source / "llm_state.json")
    once(root / "observations.json", {
        "ordered_labeled_ids": state.context.ids(state.labeled),
        "ordered_candidate_ids": state.context.ids(state.pool),
        "observations_ml": state.truth.tolist(), "acquired_history": frozen["history"]})
    artifact_names = ("labeled_indices.npy", "unlabeled_indices.npy", "validation_indices.npy",
                      "validation_predictions.npy", "fit_receipt.json", "llm_state.json", "memory.json",
                      "observed_feedback.json", "predictions.csv.gz", "best.pt", "observations.json")
    once(root / "manifest.json", {**state.round_identity(), "checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
         "checkpoint_state_hash": fit["fit"]["checkpoint_state_hash"],
         "training_contract": state.context.training_config(0),
         "study_contract_sha256": sha(args.output / "contract.json"),
         "target_scales": state.context.preprocessing["target_scales"],
         "files": {name: sha(root / name) for name in artifact_names}})
    return root


def advance(args, state, stage, fit, proposal, receipt):
    outgoing = state.directory
    executed, memory = original._finalize(state, stage, fit, proposal, receipt)
    selected = state.select(fit)
    require(selected["outgoing_ids"] == executed["final_ids"], "frozen scientific candidate order changed")
    state.reveal_next(selected)
    next_fit = state.fit_current()
    once(state.directory / "memory.json", memory)
    if not (state.directory / "llm_state.json").is_file():
        previous = FrozenState(**read(outgoing / "llm_state.json"))
        feedback = original._feedback(state, stage, proposal, executed["final_ids"])
        once(state.directory / "observed_feedback.json", feedback)
        original._update_state(state, args.data_root, previous, next_fit, feedback)
    if state.round == SPLIT:
        seal_split(args, state, next_fit)
    return next_fit


def switch_state(args, seed):
    root = args.output / "handoffs" / str(seed)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = read(manifest_path)
    require(manifest["seed"] == seed and manifest["method"] == METHOD and manifest["round"] == SPLIT
            and manifest["active_labels"] == BUDGETS[SPLIT]
            and manifest["study_contract_sha256"] == sha(args.output / "contract.json"),
            "unexpected L525 origin for the IVR branch")
    v3.verify_files(root, manifest["files"])
    once(args.output / "switch" / "numerical_contract.json", {
        "study_contract_sha256": manifest["study_contract_sha256"],
        "source_round": SPLIT, "terminal_round": TERMINAL, "method": "current_ivr",
        "configuration": cuda.CONFIG["acquisition"]["gradient"],
        "v4_source_sha256": {name: sha(v4.STUDY / name) for name in v4.SOURCE_FILES},
        "gradient_source_sha256": {"run_cuda.py": sha(Path(cuda.__file__)),
                                   "gradients.py": sha(cuda.STUDY / "gradients.py")},
        "test_truth_access_count": 0, "new_llm_requests_allowed": 0,
    })
    context = seq.SequentialSeedContext(seed, original.admission.formal_partition(seed),
                                       args.output / "contexts" / str(seed), original.PREREG)
    labeled = np.load(root / "labeled_indices.npy", allow_pickle=False)
    pool = np.load(root / "unlabeled_indices.npy", allow_pickle=False)
    stored = read(root / "observations.json")
    fit = read(root / "fit_receipt.json")["fit"]
    require(stored["ordered_labeled_ids"] == context.ids(labeled)
            and stored["ordered_candidate_ids"] == context.ids(pool)
            and manifest["training_contract"] == context.training_config(0)
            and manifest["target_scales"] == context.preprocessing["target_scales"]
            and manifest["checkpoint_sha256"] == fit["checkpoint_sha256"] == sha(root / "best.pt"),
            "sealed L525 branch differs in order, checkpoint, or training")
    admitted = {"labeled": labeled, "pool": pool, "checkpoint": root / "best.pt", "fit": fit,
                "origin": "new_scientific_purellm_L525", "source_receipt_sha256": sha(manifest_path)}
    state = v4.PairedTrajectory("current_ivr", context, args.output / "switch" / "rounds" / f"IVR-{seed}",
                               args.anchor_root, admitted, SPLIT, {})
    require(np.array_equal(state.truth, np.asarray(stored["observations_ml"])),
            "IVR branch observations differ from the L525 handoff")
    return state


def record_terminal_failure(root, seed, index):
    """Seal a confirmed scientific rejection, keeping the planned seed in both reports."""
    job = primary_id(seed, index)
    primary = root / "outbox" / job
    repair = primary.with_name(job + "-repair")
    fit = root / "pure" / "rounds" / f"B-{seed}" / f"round_{index:02d}"
    audit_path = primary / "offline_revalidation.json"
    failure_path = primary / "unavailable.json"
    audit = read(audit_path)
    diagnostics = audit["errors"]
    require(seed in SEEDS and INITIAL <= index < TERMINAL and bool(diagnostics)
            and audit["job"] == job and audit["original_failure_sha256"] == sha(failure_path)
            and audit["validation"]["valid"] is False and audit["validation"]["errors"] == diagnostics
            and all(error["code"] != "format_error" for error in diagnostics)
            and not (primary / "accepted_proposal.json").is_file()
            and not any((fit / name).exists() for name in ("selection_receipt.json", "reveal_receipt.json")),
            "a terminal failure requires a final scientific rejection from the same unrevealed source round")
    route = read(root / "qualification_release.json")
    source = read(fit / "fit_receipt.json")
    require((source["seed"], source["method"], source["round"], source["active_labels"],
             source["test_truth_access_count"]) == (seed, METHOD, index, BUDGETS[index], 0),
            "terminal rejection was recorded against another fitted source round")
    artifacts = {"source_fit_receipt": fit / "fit_receipt.json", "unavailable": failure_path,
                 "offline_revalidation": audit_path}
    for role, directory in (("primary", primary), ("repair", repair)):
        request_path = directory / "request.json"
        reply = original._response(directory, request_path, directory.name)
        require(reply is not None and reply["status"] == "completed" and reply["model"] in original.MODEL
                and reply["key_slot"] == route["key_slot"] and reply["wire_mode"] == route["wire_mode"]
                and reply["model_identity"]["reported_reasoning_effort"] == "xhigh",
                "a terminal scientific failure cannot substitute for an interrupted or unqualified model reply")
        reply_path = directory / "reconciled_provider_reply.json"
        if not reply_path.is_file():
            reply_path = directory / "provider_reply.json"
        artifacts.update({f"{role}_request": request_path, f"{role}_reply": reply_path})
    terminal_path = root / "terminal_failures" / f"{seed}.json"
    once(terminal_path, {"seed": seed, "source_round": index, "last_sealed_budget": BUDGETS[index],
         "failed_stage": f"L{BUDGETS[index]}→{BUDGETS[index + 1]}",
         "status": "TERMINAL_SCIENTIFIC_FAILURE", "reason": "frozen_rejection_after_single_scientific_repair",
         "a2_handoff_available": (root / "handoffs" / str(seed) / "manifest.json").is_file(),
         "study_contract_sha256": sha(root / "contract.json"), "diagnostics": diagnostics,
         "file_sha256": {role: sha(path) for role, path in artifacts.items()}, "test_truth_access_count": 0})
    return terminal_path


def revalidate_paid_failure(root, data_root, seed, index):
    """Replay a known failed paid repair from immutable science state, on CPU and without label access."""
    job = primary_id(seed, index)
    request_path = root / "outbox" / job / "request.json"
    repair_request = request_path.parent.with_name(job + "-repair") / "request.json"
    require(all(original._response(path.parent, path, path.parent.name) is not None
                for path in (request_path, repair_request)), "the original paid replies are required for offline replay")
    route = root / "pure" / "rounds" / f"B-{seed}"
    node = route / f"round_{index:02d}"
    fit = read(node / "fit_receipt.json")
    frozen = FrozenState(**read(node / "llm_state.json"))
    require((seed, index, fit["fit"]["checkpoint_sha256"]) == (frozen.seed, frozen.round, frozen.checkpoint)
            and frozen.provenance["fit_audit_sha256"] == sha(node / "fit_audit.json")
            and (request_path.parent / "unavailable.json").is_file(), "invalid source for offline repair validation")
    stage = llm.stage_proposal(data_root, frozen, endpoint_scales=read(route / "source.json")["target_scales"],
                               snapshot=read(node / "memory.json"))
    request = read(request_path)
    stage = resume.bind_existing_stage(stage, request, job)
    _, receipt, status = decision(stage, request_path, request, read(root / "qualification_release.json"),
                                  offline_recheck=True)
    require(receipt is None and status == "UNAVAILABLE", "offline replay did not confirm a terminal rejection")
    return record_terminal_failure(root, seed, index)


def cohort_progress(args):
    numerical = args.mode == "switch"
    routes = args.output / ("switch" if numerical else "pure") / "rounds"
    first, prefix = (SPLIT, "IVR") if numerical else (INITIAL, "B")
    progress = {}
    for seed in SEEDS:
        route = routes / f"{prefix}-{seed}"
        known = first - 1
        for index in range(first, TERMINAL + 1):
            node = route / f"round_{index:02d}"
            if not (node / "fit_receipt.json").is_file():
                break
            if not numerical and (not (node / "llm_state.json").is_file() or index == SPLIT
                    and not (args.output / "handoffs" / str(seed) / "manifest.json").is_file()):
                break
            known = index
        failure = args.output / "terminal_failures" / f"{seed}.json"
        blocked = failure.is_file() and (not numerical or not (args.output / "handoffs" / str(seed)
                                                              / "manifest.json").is_file())
        point = {"last_sealed_round": known if known >= first else None,
                 "last_sealed_budget": BUDGETS[known] if known >= first else None,
                 "new_fits": max(0, known - first),
                 "trajectory_status": "COMPLETE" if known == TERMINAL else "IN_PROGRESS"}
        if blocked:
            point.update(trajectory_status="BLOCKED_NO_L525_HANDOFF" if numerical else "TERMINAL_SCIENTIFIC_FAILURE",
                         terminal_failure_sha256=sha(failure))
        progress[str(seed)] = point
    return progress, routes, prefix


def run(args, packages, gpu):
    stage_a, route = qualification(args, packages, gpu)
    status_path = args.output / ("switch_status.json" if args.mode == "switch" else "status.json")
    statuses = {}
    reserve = 480 if args.mode == "switch" else 150
    for seed in args.seeds or SEEDS:
        if time.time() + reserve >= args.deadline_unix:
            statuses[str(seed)] = "PAUSED_FOR_DEADLINE"
        elif args.mode == "switch":
            state = switch_state(args, seed)
            if state is None:
                statuses[str(seed)] = "WAITING_FOR_L525"
            else:
                state.restore(args.round)
                require(state.round == args.round, f"seed {seed}: missing prior IVR transition")
                state.step()
                statuses[str(seed)] = "SEALED"
        else:
            state = prepare_state(args, seed, stage_a)
            state.restore(args.round)
            require(state.round == args.round, f"seed {seed}: missing prior scientific transition")
            if state.round == SPLIT and not (args.output / "handoffs" / str(seed) / "manifest.json").is_file():
                seal_split(args, state, state.fit_current())
            fit = state.fit_current()
            scientific, request_path, request = scientific_stage(args, state, fit)
            if args.mode == "stage":
                statuses[str(seed)] = "STAGED"
            else:
                result, receipt, pending = decision(scientific, request_path, request, route)
                if pending:
                    statuses[str(seed)] = pending
                else:
                    next_fit = advance(args, state, scientific, fit, result, receipt)
                    if state.round < TERMINAL and time.time() + reserve < args.deadline_unix:
                        scientific_stage(args, state, next_fit)
                    statuses[str(seed)] = "SEALED"
        print(f"{args.mode} seed {seed} L{BUDGETS[args.round]}: {statuses[str(seed)]}", flush=True)
        original.atomic_json(status_path, {"mode": args.mode, "round": args.round, "gpu_uuid": gpu,
                             "status": "PARTIAL", "progress": statuses, "test_truth_access_count": 0})
    cohort, routes, prefix = cohort_progress(args)
    all_sealed = all((point["last_sealed_round"] or 0) >= args.round + 1 for point in cohort.values())
    finished = [seed for seed, point in cohort.items() if point["trajectory_status"] == "COMPLETE"]
    complete = len(finished) == len(SEEDS)
    exhausted = all(point["trajectory_status"] != "IN_PROGRESS" for point in cohort.values())
    if exhausted:
        completion_path = routes.parent / ("complete.json" if complete else "eligible_complete.json")
        once(completion_path, {"study_contract_sha256": sha(args.output / "contract.json"),
             "gpu_uuid": gpu, "status": "COMPLETE" if complete else "PARTIAL", "cohort": cohort,
             "planned_seeds": list(SEEDS), "completed_seeds": [int(seed) for seed in finished],
             "test_truth_access_count": 0, "terminal_fit_receipts_sha256": {seed: sha(routes / f"{prefix}-{seed}"
                  / f"round_{TERMINAL:02d}" / "fit_receipt.json") for seed in finished}})
    status = "COMPLETE" if complete else "NODE_COMPLETE" if all_sealed else "PARTIAL"
    original.atomic_json(status_path, {"mode": args.mode, "round": args.round, "gpu_uuid": gpu,
                         "status": status, "progress": statuses, "cohort": cohort,
                         "eligible_work_exhausted": exhausted, "test_truth_access_count": 0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "source", "data-root", "anchor-root", "stage-a", "lease-root"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--mode", choices=("stage", "advance", "switch"), required=True)
    parser.add_argument("--round", type=int, choices=range(INITIAL, TERMINAL), required=True)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--deadline-unix", type=int, required=True)
    args = parser.parse_args()
    if args.mode == "switch" and args.round < SPLIT:
        parser.error("the numerical branch starts at L525")
    if args.seeds and list(dict.fromkeys(args.seeds)) != args.seeds:
        parser.error("seed selection must be unique")
    if args.output.is_relative_to(args.source) or args.source.is_relative_to(args.output):
        parser.error("the continuation output must be disjoint from the original Task D")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    gpu = cuda.bind_cuda_before_runtime(args.gpu)
    require(args.lease_root.name == gpu, "lease is for a different physical GPU")
    original.check_inputs()
    args.output.mkdir(parents=True, exist_ok=True)
    legacy = cuda.legacy_adapter()
    lock_name = "switch" if args.mode == "switch" else "pure"
    with (args.output / f".{lock_name}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"the {lock_name} route has an active worker; waiting for an available slot", flush=True)
            raise SystemExit(75) from None
        try:
            with cuda.physical_gpu_lease(args.lease_root, args.gpu):
                _, packages = legacy.frozen_inputs()
                device = legacy.configure_device()
                cuda.verified_cuda_uuid(device, gpu)
                require(torch.cuda.get_device_capability(device) == (8, 0), "expected the qualified A100")
                with legacy.cuda_adapter(device):
                    run(args, packages, gpu)
        except RuntimeError as error:
            busy = (f"physical GPU {args.gpu} has an active shared lease",
                    f"physical GPU {args.gpu} has an active compute process")
            if str(error) not in busy:
                raise
            print(f"{error}; waiting for the next available work slot", flush=True)
            raise SystemExit(75) from None


if __name__ == "__main__":
    main()
