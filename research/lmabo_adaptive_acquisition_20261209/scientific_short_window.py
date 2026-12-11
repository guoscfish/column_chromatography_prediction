"""Stage and advance the two-round N-origin Scientific PureLLM Sol/max branch."""

import argparse
import fcntl
import os
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import FrozenState
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, once, read

from .numerical_short_window import admitted_device, cuda, history, original, physical_lease, seq
from .scientific_switch import SWITCH_SCHEMA, stage_scientific

START, END = 3, 5
MODEL, EFFORT = "gpt-6.2-sol", "max"
KEY_SLOT, WIRE_MODE = "key_01", "responses_stream"
ROUTE = "lmabo-n-origin-scientific-sol-max-v1"


def job_id(seed, index):
    return f"lmabo-n-scientific-{seed}-r{index}"


def primary_request(output, seed, index, packet, previous=None):
    name = job_id(seed, index)
    path = output / "outbox" / name / "request.json"
    request = {"job_id": name, "kind": "formal", "attempt": 0, **packet}
    once(path, request)
    if previous is not None:
        once(path.with_name("ready.json"), {
            "job_id": name, "request_sha256": history.sha(path), "seed": seed, "round": index,
            "previous_request_sha256": previous["request_sha256"],
            "previous_reply_file_sha256": previous["reply_file_sha256"],
            "checkpoint_sha256": packet["binding"]["checkpoint_sha256"], "test_truth_access_count": 0,
        })
    return path, request


def admitted_packet(args, seed):
    archive = read(args.admission)
    if archive["archive_contract_sha256"]["task_d"] != history.sha(args.source / "contract.json"):
        raise ValueError("archive admission belongs to a different Task D run")
    entry, = [row for row in archive["states"] if row["seed"] == seed and row["origin"] == "N"]
    endpoint = entry["task_d_fit_nodes"]["429"]
    start = args.staged / f"seed_{seed}"
    frozen, packet_path, state_path = (start / name for name in ("staged.json", "private_request.json", "private_state.json"))
    staging, packet, state = read(frozen), read(packet_path), read(state_path)
    binding = packet["binding"]
    require = history.require
    require(entry["archive_status"] == "VERIFIED" and entry["published_task_d_match"] is True,
            "numerical origin did not pass the archive and publication checks")
    require(staging["status"] == "STAGED_ONLY" and staging["seed"] == seed and staging["budget"] == 429
            and staging["verified_archive_observations"] == 96
            and all(staging[name] == 0 for name in ("new_labels", "new_fits", "api_requests", "test_truth_access_count"))
            and staging["request_file_sha256"] == history.sha(packet_path)
            and staging["state_file_sha256"] == history.sha(state_path)
            and staging["archive_admission_sha256"] == history.sha(args.admission),
            "private staged packet or state differs from its admission receipt")
    require(set(packet) == {"messages", "binding"} and binding["seed"] == seed and binding["round"] == START
            and staging["schema_version"] == binding["schema_version"] == SWITCH_SCHEMA
            and staging["source_checkpoint_sha256"] == endpoint["checkpoint_sha256"] == binding["checkpoint_sha256"]
            and digest(packet["messages"]) == binding["base_messages_sha256"]
            and state["state"]["provenance"]["ordered_L_sha256"] == endpoint["ordered_l_sha256"]
            and state["state"]["provenance"]["ordered_U_sha256"] == endpoint["ordered_u_sha256"],
            "L429 science request does not bind the exact numerical source state")
    return endpoint, staging, packet, state


def bound_reply(path, request):
    """Accept only a complete exact-route reply bound to these immutable request bytes."""
    response = original._response(path.parent, path, request["job_id"])
    if response is None:
        return None, None, "WAITING_FOR_PROPOSAL"
    reply_path = path.with_name("reconciled_provider_reply.json")
    if not reply_path.is_file():
        reply_path = path.with_name("provider_reply.json")
    identity = response.get("model_identity") or {}
    expected = {"provider": "tremend", "requested_model": MODEL, "served_model": MODEL,
                "requested_reasoning_effort": EFFORT, "reported_reasoning_effort": EFFORT}
    auth = response.get("authorization_sha256")
    if (response.get("status") != "completed" or response.get("model") != MODEL
            or response.get("key_slot") != KEY_SLOT or response.get("wire_mode") != WIRE_MODE
            or any(identity.get(key) != value for key, value in expected.items())
            or not isinstance(response.get("response_id"), str) or not response["response_id"]
            or not isinstance(response.get("text"), str) or not response["text"]
            or not isinstance(auth, str) or len(auth) != 64 or any(char not in "0123456789abcdef" for char in auth)):
        once(path.with_name("unavailable.json"), {"job_id": request["job_id"], "request_sha256": history.sha(path),
                                                  "observed_status": response.get("status"),
                                                  "reply_file_sha256": history.sha(reply_path)})
        return None, None, "UNAVAILABLE_TRANSPORT"
    evidence = {
        **{name: response.get(name) for name in ("job_id", "request_sha256", "response_id", "provider_request_id",
                                                "model", "model_identity", "wire_mode", "key_slot", "usage",
                                                "authorization_sha256")},
        "reply_file_sha256": history.sha(reply_path),
    }
    return response, evidence, None


def repair_request(stage, path, request, rejected, prior_attempt):
    scope, messages = history.llm.repair_request(stage, rejected)
    patch = path.parent.with_name(path.parent.name + "-repair") / path.name
    scope_sha = digest(scope)
    repair_id = scope.get("repair_id") or digest({"binding": stage.binding, "scope": scope})[:20]
    binding = {
        **stage.binding, "repair_id": repair_id, "repair_scope_sha256": scope_sha,
        "primary_request_sha256": history.sha(path),
    }
    job = {**request, "job_id": patch.parent.name, "attempt": 1, "binding": binding, "messages": messages}
    once(patch, job)
    once(patch.with_name("ready.json"), {
        "job_id": job["job_id"], "request_sha256": history.sha(patch), "seed": stage.binding["seed"],
        "round": stage.binding["round"], "previous_request_sha256": prior_attempt["request_sha256"],
        "previous_reply_file_sha256": prior_attempt["reply_file_sha256"], "test_truth_access_count": 0,
        "approved_repair_scope_sha256": scope_sha,
    })
    return scope, patch, job


def receive_decision(stage, path, request):
    reply, attempt, status = bound_reply(path, request)
    if status:
        return None, None, status
    result = history.assess(stage, reply["text"])
    attempts = [attempt]
    if not result.valid:
        scope, patch, job = repair_request(stage, path, request, result, attempt)
        reply, attempt, status = bound_reply(patch, job)
        if status:
            return None, None, "WAITING_FOR_REPAIR" if status == "WAITING_FOR_PROPOSAL" else status
        attempts.append(attempt)
        result = history.assess(stage, reply["text"], prior=result, scope=scope)
    if not result.valid:
        once(path.with_name("scientific_rejection.json"), {"job_id": request["job_id"],
             "errors": result.errors, "attempts": attempts, "test_truth_access_count": 0})
        return None, None, "SCIENTIFIC_REJECTED"
    receipt = {**result.receipt(), **attempt, "route": ROUTE, "attempts": attempts}
    once(path.with_name("accepted_proposal.json"), receipt)
    return result, receipt, None


def numeric_origin(args, seed, context, endpoint):
    source = args.source / "phase_D" / "rounds" / f"A-{seed}"
    origin = source / "round_03"
    fit_path = origin / "fit_receipt.json"
    fit = read(fit_path)
    metadata = read(source / "source.json")
    labeled, pool, validation = [original.phase_integrity.checked_array(origin, fit, name)
                                 for name in ("labeled_indices", "unlabeled_indices", "validation_indices")]
    checkpoint = origin / "model/best.pt"
    history.require(
        history.sha(fit_path) == endpoint["fit_receipt_sha256"]
        and history.sha(checkpoint) == endpoint["checkpoint_sha256"] == fit["fit"]["checkpoint_sha256"]
        and original.stable_hash(context.ids(labeled)) == endpoint["ordered_l_sha256"]
        and original.stable_hash(context.ids(pool)) == endpoint["ordered_u_sha256"]
        and np.array_equal(validation, context.roles["validation"])
        and metadata["training"] == context.training_config(0)
        and metadata["context_hash"] == original.stable_hash(context.context_contract)
        and metadata["target_scales"] == context.preprocessing["target_scales"],
        "Task D fit, initialization contract or ordered support changed",
    )
    admitted = {"labeled": labeled, "pool": pool, "checkpoint": checkpoint, "fit": fit["fit"],
                "origin": "task_d_current_ivr_L429_sol_max", "source_receipt_sha256": history.sha(fit_path)}
    return admitted, fit


def run_seed(args, seed, gpu, contract, packages):
    endpoint, staging, private, saved_state = admitted_packet(args, seed)
    # The sealed initial inference stays attributable to its original GPU. All
    # subsequent fits in this branch share the independently qualified live GPU.
    context = seq.SequentialSeedContext(seed, original.admission.formal_partition(seed),
                                        args.output / "contexts" / str(seed), original.PREREG)
    admitted, origin_fit = numeric_origin(args, seed, context, endpoint)
    metadata = {
        "seed": seed, "experiment_lane": "historical-development", "origin_strategy": "N",
        "executed_strategy": "S", "budgets": [429, 461, 493], "checkpoint": endpoint["checkpoint_sha256"],
        "source_gpu_uuid": contract["gpu_uuid"], "initial_staging_gpu_uuid": staging["physical_gpu_uuid"],
        "physical_gpu_uuid": gpu, "packages": packages,
        "task_d_contract_sha256": history.sha(args.source / "contract.json"),
        "bridge_sha256": history.sha(args.parity) if gpu != contract["gpu_uuid"] else None,
        "archive_admission_sha256": history.sha(args.admission),
        "initial_private_request_sha256": staging["request_file_sha256"],
        "initial_private_state_sha256": staging["state_file_sha256"], "test_truth_access_count": 0,
        "model": MODEL, "reasoning_effort": EFFORT, "wire_mode": WIRE_MODE, "key_slot": KEY_SLOT,
        "scientific_protocol": SWITCH_SCHEMA, "route": ROUTE, "runner_sha256": history.sha(Path(__file__)),
    }
    once(args.output / f"seed_{seed}_contract.json", metadata)
    state = original.ScientificTrajectory(
        original.ARMS["B"], context, args.output / "rounds" / f"S-{seed}", args.anchor_root, admitted, START, {},
    )
    fit = state.fit_current()
    for metric in ("combined_normalized_rmse", "V1_rmse", "V2_rmse"):
        if not np.isclose(fit["validation"][metric], origin_fit["validation"][metric], rtol=0, atol=2e-7):
            raise RuntimeError(f"N-origin L429 bridged prediction differs in {metric}")
    once(state.directory / "llm_state.json", saved_state["state"])
    once(state.directory / "memory.json", saved_state["memory"])
    rounds = []
    previous = None
    while state.round < END:
        frozen = FrozenState(**read(state.directory / "llm_state.json"))
        snapshot = read(state.directory / "memory.json")
        history.require((frozen.seed, frozen.round, frozen.checkpoint) == (seed, state.round, fit["fit"]["checkpoint_sha256"])
                        and set(frozen.provenance["expected_candidates"]) == set(context.ids(state.pool))
                        and set(frozen.provenance["expected_observed"]) == set(context.ids(state.labeled)),
                        "scientific packet no longer matches the fit and ordered branch")
        stage = stage_scientific(args.data_root, frozen, endpoint_scales=context.preprocessing["target_scales"],
                                 memory=snapshot)
        packet = private if state.round == START else {"binding": stage.binding, "messages": stage.messages}
        # Replay keeps previous exact message bytes even if dictionary order
        # changes on disk; the original compatibility check binds their values.
        existing = args.output / "outbox" / job_id(seed, state.round) / "request.json"
        if existing.is_file() and state.round != START:
            saved = read(existing)
            packet = {name: saved[name] for name in ("binding", "messages")}
        name = job_id(seed, state.round)
        candidate = {"job_id": name, "kind": "formal", "attempt": 0, **packet}
        stage = history.resume.bind_existing_stage(stage, candidate, name)
        path, job = primary_request(args.output, seed, state.round, packet, previous)
        decision, receipt, status = receive_decision(stage, path, job)
        if status:
            return {"seed": seed, "round": state.round, "status": status}
        rounds.append({
            "source_budget": fit["active_labels"], "selected_request_sha256": receipt["request_sha256"],
            "selected_reply_file_sha256": receipt["reply_file_sha256"], "attempts": receipt["attempts"],
        })
        source_round = state.round
        already_fit = state.root / f"round_{source_round + 1:02d}" / "fit_receipt.json"
        if not already_fit.is_file() and time.time() + 180 >= args.deadline:
            return {"seed": seed, "round": state.round, "status": "WAITING_FOR_COMPUTE_LEASE"}
        fit = history.advance(args, state, stage, fit, decision, receipt)
        previous = receipt
    curve = []
    for index in range(START, END + 1):
        node = state.root / f"round_{index:02d}" / "fit_receipt.json"
        result = read(node)
        curve.append({"budget": result["active_labels"], "development": result["validation"],
                      "checkpoint_sha256": result["fit"]["checkpoint_sha256"], "fit_receipt_sha256": history.sha(node),
                      "fit_wall_seconds": result["fit_wall_seconds"]})
    once(args.output / f"seed_{seed}_complete.json", {"contract": metadata, "curve": curve,
                                                    "scientific_attempts": rounds})
    return {"seed": seed, "round": END, "status": "COMPLETE"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("stage", "advance"))
    for field in ("source", "output", "staged", "admission"):
        parser.add_argument(f"--{field}", required=True, type=lambda value: Path(value).resolve())
    for field in ("data-root", "anchor-root", "lease-root", "parity"):
        parser.add_argument(f"--{field}", type=lambda value: Path(value).resolve())
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--deadline", type=int)
    parser.add_argument("--seeds", type=int, nargs="+", choices=history.SEEDS, required=True)
    args = parser.parse_args()
    if (any(args.output.is_relative_to(path) or path.is_relative_to(args.output) for path in (args.source, args.staged))
            or len(set(args.seeds)) != len(args.seeds)):
        parser.error("output must be separate from the archives and staging; seeds must be unique")
    os.umask(0o077)
    args.output.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (args.output / ".coordinator.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "stage":
            for seed in args.seeds:
                _, _, private, _ = admitted_packet(args, seed)
                path, _ = primary_request(args.output, seed, START, private)
                print({"seed": seed, "round": START, "status": "STAGED",
                       "request_sha256": history.sha(path)}, flush=True)
            return
        if any(getattr(args, flag) is None for flag in ("data_root", "anchor_root", "lease_root", "parity",
                                                        "gpu", "deadline")):
            parser.error("advance requires data root, anchor root, lease root, parity, GPU and deadline")
        gpu = cuda.bind_cuda_before_runtime(args.gpu)
        original.check_inputs()
        legacy = cuda.legacy_adapter()
        _, packages = legacy.frozen_inputs()
        contract = admitted_device(args.source, packages, gpu, args.parity)
        locks = list(args.lease_root.glob("physical-gpu-*.lock"))
        if args.lease_root.name != gpu or len(locks) != 1 or not locks[0].is_file():
            parser.error("the lock must be the canonical physical GPU lock")
        with physical_lease(locks[0], gpu):
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, gpu)
            with legacy.cuda_adapter(device), threadpool_limits(2):
                for seed in args.seeds:
                    print(run_seed(args, seed, gpu, contract, packages), flush=True)


if __name__ == "__main__":
    main()
