"""Qualify Task D's common L333 states and execute the three revision arms."""

from argparse import ArgumentParser
import fcntl
from pathlib import Path
from time import perf_counter, time
from types import SimpleNamespace

import numpy as np
import torch

from research.llm_numerical_overnight_20261205 import resume_task_d, task_d
from research.llm_numerical_overnight_20261205.summarize_task_d import features, validation_response
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, once, read

from .revision import BatchEvaluator, build_dependencies, choose_d, diagnose


INITIAL_RUNNER_SHA256 = "2a958bf5243f464c01344a34e98636ddc2179e7ca2fcb9ed1ccf9e216fe0d3a2"
SERIALIZATION_RUNNER_SHA256 = "095649299280c09202a1427c31b8e221229aea2c0d565374a4e7070bdc79c61b"


def qualified_bank(source, state, fit, gpu_uuid):
    cuda = task_d.cuda
    config = cuda.CONFIG["acquisition"]["gradient"]
    key = [config["sketch_dimension"], state.seed + config["projection_seed_offset"]]
    inputs = {
        "ordered_ids_hash": stable_hash(state.context.ids(np.r_[state.labeled, state.pool])),
        "checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
        "mapping": key,
        "code_sha256": sha256_file(cuda.STUDY / "gradients.py"),
        "device_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "torch_version": str(torch.__version__),
    }
    stem = source / "gradient_cache" / stable_hash(inputs)
    matrix = stem.with_suffix(".npy")
    receipt = stem.with_suffix(".json")
    record = read(receipt)
    if (record["input"] != inputs or record["matrix_sha256"] != sha256_file(matrix)
            or record["backend"]["engine"] != "row"
            or str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
            != gpu_uuid.lower().removeprefix("gpu-")):
        raise RuntimeError("archived L333 bank does not qualify; no gradient extraction is scheduled")
    raw = np.load(matrix, allow_pickle=False)
    if raw.shape != (len(state.labeled) + len(state.pool), 2, key[0]) or not np.isfinite(raw).all():
        raise RuntimeError("archived L333 bank has invalid dimensions or values")
    scale = np.array([state.context.preprocessing["target_scales"][end] for end in ("V1", "V2")])
    return raw / scale[None, :, None], sha256_file(receipt)


def source_state(args, seed, gpu_uuid):
    source = args.source
    context = task_d.seq.SequentialSeedContext(
        seed, task_d.admission.formal_partition(seed), source / "contexts" / str(seed), task_d.PREREG,
    )
    stage_a = read(args.stage_a / "queue_contract.json")
    admitted = task_d.v4.admit_origin(args, context, "common", 0, stage_a)
    source_args = SimpleNamespace(output=source, anchor_root=args.anchor_root)
    pure = task_d._make_state(source_args, context, admitted, "B")
    cached = pure.directory
    fit = read(cached / "fit_receipt.json")
    pure.verify_fit(fit)
    stage = task_d._stage_state(pure, args.data_root, fit)
    request_path = source / "outbox" / f"d-formal-shared-{seed}-r0" / "request.json"
    request = read(request_path)
    stage = resume_task_d.bind_existing_stage(stage, request, request_path.parent.name)
    receipt = read(cached / "proposal_receipt.json")
    accepted_path = request_path.parent / "accepted_proposal.json"
    final_path = request_path.parent.with_name(receipt["job_id"]) / "request.json"
    provider = task_d._response(final_path.parent, final_path, receipt["job_id"])
    if (request["binding"] != stage.binding or request["messages"] != stage.messages
            or read(accepted_path) != receipt or digest(stage.binding) != receipt["binding_sha256"]
            or not receipt["valid"] or provider is None or provider["status"] != "completed"
            or receipt["request_sha256"] != sha256_file(final_path)
            or receipt["response_id"] != provider["response_id"]
            or (receipt["key_slot"], receipt["wire_mode"]) != ("key_01", "responses_stream")):
        raise RuntimeError("original B32 does not bind the frozen request, candidate order and accepted response")
    chosen = pure.select(fit)
    if chosen["outgoing_ids"] != receipt["canonical_ids"]:
        raise RuntimeError("original executed PureLLM B32 differs from the accepted original proposal")
    pool_ids = context.ids(pure.pool)
    original = task_d.v3.b32_positions(chosen["outgoing_ids"], pool_ids).tolist()
    source_arms = {}
    for arm in ("A", "B", "C"):
        state = task_d._make_state(source_args, context, admitted, arm)
        old_fit = read(state.directory / "fit_receipt.json")
        state.verify_fit(old_fit)
        if old_fit["fit"]["checkpoint_sha256"] != fit["fit"]["checkpoint_sha256"]:
            raise RuntimeError("common L333 checkpoints do not match")
        selection = state.select(old_fit)
        source_arms[arm] = task_d.v3.b32_positions(selection["outgoing_ids"], pool_ids).tolist()
    ivr = source_arms["A"]
    prepared = read(source / "phase_D" / "rounds" / f"C-{seed}" / "round_00" / "original_ivr.json")
    if (prepared["checkpoint"] != fit["fit"]["checkpoint_sha256"]
            or prepared["pool"] != pure.round_identity()["pool_ids_hash"] or prepared["positions"] != ivr):
        raise RuntimeError("archived IVR B32 differs from the qualified original selection")
    bank, bank_receipt = qualified_bank(source, pure, fit, gpu_uuid)
    evaluator = BatchEvaluator(bank, len(pure.labeled), sorted(set(original) | set(ivr)))
    expected = prepared["audit"]["initial_risk"] - prepared["audit"]["final_risk"]
    if not np.isclose(evaluator(ivr), expected, atol=1e-10, rtol=1e-7):
        raise RuntimeError("complete batch IVR replay differs from the archived numerical selection")
    proposals = task_d._proposal_positions(
        pure, stage, SimpleNamespace(**{key: receipt[key] for key in ("canonical_ids", "plan", "comparisons")}),
    )
    deps = build_dependencies(original, proposals)
    return context, admitted, stage, receipt, source_arms, pool_ids, evaluator, deps, {
        "gpu_uuid": gpu_uuid, "bank_receipt_sha256": bank_receipt,
        "start_fit_sha256": sha256_file(cached / "fit_receipt.json"),
        "start_checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
        "ordered_L_sha256": pure.round_identity()["labeled_ids_hash"],
        "ordered_U_sha256": pure.round_identity()["pool_ids_hash"],
        "original_request_sha256": sha256_file(request_path),
        "accepted_original_proposal_sha256": sha256_file(cached / "proposal_receipt.json"),
        "original_ivr_gain": expected,
        "new_gradient_banks": 0,
        "test_truth_access_count": 0,
    }


def revision_job(args, arm, seed, staged, evaluator):
    from .revision_protocol import RevisionError, revision_retry, validate_revision

    job_id = f"b-formal-{arm}-{seed}-r0"
    request_dir = args.output / "outbox" / job_id
    job = {"job_id": job_id, "kind": "formal", "attempt": 0,
           "binding": staged.binding, "messages": staged.messages}
    once(request_dir / "request.json", job)
    reply = task_d._response(request_dir, request_dir / "request.json", job_id)
    prior_error = None
    for attempt in (0, 1):
        if reply is None:
            return None, "WAITING_FOR_REPLY"
        identity = reply.get("model_identity") or {}
        if (reply["status"] != "completed" or reply["model"] not in task_d.MODEL
                or (reply["key_slot"], reply["wire_mode"]) != ("key_01", "responses_stream")
                or (identity.get("provider"), identity.get("served_model"),
                    identity.get("requested_reasoning_effort"), identity.get("reported_reasoning_effort"))
                != ("tremend", "gpt-6.2-astra", "xhigh", "xhigh")
                or not reply["response_id"]):
            return None, "TRANSPORT_STOPPED"
        try:
            result = validate_revision(staged, reply["text"], evaluator, prior_error=prior_error)
        except RevisionError as err:
            once(request_dir / "validation_failure.json", {"error": str(err)})
            if attempt:
                return None, "VALIDATION_FAILED"
            prior_error = err
            patch = {**job, "job_id": job_id + "-repair", "attempt": 1,
                     "messages": revision_retry(staged, err)}
            request_dir = request_dir.with_name(patch["job_id"])
            once(request_dir / "request.json", patch)
            reply = task_d._response(request_dir, request_dir / "request.json", patch["job_id"])
        else:
            return {**result, "api_job": reply["job_id"], "api_request_sha256": reply["request_sha256"],
                    "api_response_id": reply["response_id"], "api_usage": reply["usage"],
                    "api_model_identity": identity,
                    "api_recovery_terminal_sha256": reply.get("recovery_terminal_sha256")}, "ACCEPTED"


def summarize(context, directory, fit):
    metrics = fit["validation"]
    valid = task_d.phase_integrity.checked_array(directory, fit, "validation_indices")
    predictions = task_d.phase_integrity.checked_array(directory, fit, "validation_predictions")
    conditions = validation_response(features(), valid, context.validation_truth, predictions[:, [1, 4]])
    for row in conditions:
        row["true_change_at_least_0p1ml"] = int(row["true_change_at_least_0p1ml"])
    return {
        "metrics": metrics,
        "condition_response": conditions,
        "fit_receipt_sha256": sha256_file(directory / "fit_receipt.json"),
        "training_seconds": fit["training_timing"].get("training_validation_checkpoint_seconds", 0),
    }


def run_fit(args, context, admitted, arm, seed, batch_ids, original_ids, decision_path):
    if batch_ids == original_ids:
        state = task_d._make_state(SimpleNamespace(output=args.source, anchor_root=args.anchor_root),
                                   context, admitted, "B")
        state.restore(1)
        if state.round != 1:
            raise RuntimeError("same-order no-swap control requires the sealed Task D L365 fit")
        return {**summarize(context, state.directory, state.fit_current()),
                "reused_original_fit": True, "new_fits": 0, "training_seconds": 0}
    state = task_d.v4.PairedTrajectory(
        "purellm_replay", context, args.output / "rounds" / f"{arm}-{seed}", args.anchor_root,
        admitted, 0, {"outgoing_ids": batch_ids, "source_sha256": sha256_file(decision_path)},
    )
    state.restore(1)
    if state.round == 0:
        start = state.fit_current()
        state.reveal_next(state.select(start))
    fit = state.fit_current()
    return {**summarize(context, state.directory, fit), "reused_original_fit": False, "new_fits": 1}


def run(args, gpu_uuid, packages):
    contract_path = args.source / "contract.json"
    contract = read(contract_path)
    if (contract["gpu_uuid"] != gpu_uuid or contract["packages"] != packages
            or contract["training_source"] != task_d.seq.code_hashes()
            or contract["test_truth_access_count"] != 0
            or read(args.source / "status.json")["status"] != "COMPLETE"):
        raise RuntimeError("Task D source GPU, software or completion gate does not match")
    task_d.v3.verify_frozen_config(read(args.stage_a / "queue_contract.json"))
    run_contract = {
        "source_contract_sha256": sha256_file(contract_path), "gpu_uuid": gpu_uuid, "packages": packages,
        "training_source": contract["training_source"], "seeds": list(task_d.SEEDS),
        "budgets": [333, 365], "maximum_main_fits": 15, "maximum_accepted_revisions": 10,
        "test_truth_access_count": 0, "maximum_swaps": 8,
        "runner_sha256": sha256_file(Path(__file__)),
        "revision_code_sha256": sha256_file(Path(__file__).with_name("revision.py")),
    }
    original_contract_path = args.output / "contract.json"
    if original_contract_path.is_file() and read(original_contract_path) == {
            **run_contract, "runner_sha256": INITIAL_RUNNER_SHA256}:
        serialization_path = args.output / "serialization_recovery.json"
        once(serialization_path, {
            "original_contract_sha256": sha256_file(original_contract_path),
            "previous_runner_sha256": INITIAL_RUNNER_SHA256, "runner_sha256": SERIALIZATION_RUNNER_SHA256,
            "changes": ["serialize the existing condition count as a Python integer",
                        "rebind archived requests with their verified original message order"],
        })
        once(args.output / "route_identity_verification.json", {
            "original_contract_sha256": sha256_file(original_contract_path),
            "serialization_recovery_sha256": sha256_file(serialization_path),
            "previous_runner_sha256": SERIALIZATION_RUNNER_SHA256, "runner_sha256": run_contract["runner_sha256"],
            "changes": ["require explicitly reported Astra/xhigh identity in all newly accepted E/F receipts",
                        "bind reconciled replies to the independent terminal recovery receipt"],
        })
    else:
        once(original_contract_path, run_contract)
    for seed in args.seeds:
        if time() + 150 >= args.deadline:
            print("PAUSED: insufficient safe time to start a new B state", flush=True)
            return
        context, admitted, stage, receipt, batches, pool_ids, evaluator, deps, qualified = source_state(args, seed, gpu_uuid)
        root = args.output / "seeds" / str(seed)
        once(root / "qualification.json", qualified)
        original, ivr = batches["B"], batches["A"]
        diagnostics_path = root / "numerical_diagnostics.json"
        if diagnostics_path.exists():
            diagnostics = read(diagnostics_path)
        else:
            diagnostics = diagnose(evaluator, original, ivr, deps)
            once(diagnostics_path, diagnostics)
        original_ids = [pool_ids[i] for i in original]
        for arm in args.arms:
            decision_path = root / f"{arm}_decision.json"
            result_path = root / f"{arm}_L365.json"
            if result_path.is_file():
                print(f"{arm}-{seed}: L365 SEALED", flush=True)
                continue
            if decision_path.is_file():
                decision = read(decision_path)
            elif arm == "D":
                started = perf_counter()
                decision = choose_d(evaluator, original, ivr, deps)
                decision["revision_seconds"] = perf_counter() - started
            else:
                from .revision_protocol import stage_revision

                staged = stage_revision(arm, stage, receipt, original, ivr, deps, pool_ids,
                                        diagnostics=diagnostics if arm == "F" else None)
                decision, status = revision_job(args, arm, seed, staged, evaluator)
                if decision is None:
                    print(f"{arm}-{seed}: {status}", flush=True)
                    continue
            batch_ids = [pool_ids[i] for i in decision["batch"]]
            once(decision_path, {**decision, "batch_ids": batch_ids, "qualification_sha256": sha256_file(root / "qualification.json")})
            if not args.stage_only and time() + 150 < args.deadline:
                result = run_fit(args, context, admitted, arm, seed, batch_ids, original_ids, decision_path)
                once(result_path, {**result, "arm": arm, "seed": seed, "budget": 365,
                                   "decision_sha256": sha256_file(decision_path), "test_truth_access_count": 0})
                print(f"{arm}-{seed}: L365 SEALED", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "output", "data-root", "anchor-root", "stage-a", "lease-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--deadline", type=int, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=task_d.SEEDS, default=task_d.SEEDS)
    parser.add_argument("--arms", nargs="+", choices=("D", "E", "F"), default=("D", "E", "F"))
    parser.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.source.resolve()) or args.source.resolve().is_relative_to(args.output.resolve()):
        parser.error("revision output and original Task D source must be isolated")
    cuda = task_d.cuda
    gpu_uuid = cuda.bind_cuda_before_runtime(args.gpu)
    if args.lease_root.name != gpu_uuid:
        raise RuntimeError("GPU lease is bound to another physical device")
    task_d.check_inputs()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".worker.lock").open("a") as worker:
        fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with cuda.physical_gpu_lease(args.lease_root, args.gpu):
            legacy = cuda.legacy_adapter()
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, gpu_uuid)
            with legacy.cuda_adapter(device):
                run(args, gpu_uuid, packages)


if __name__ == "__main__":
    main()
