"""Stage, resume or summarize A1 on the original 4g QGeoGNN training contract."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import fcntl
from functools import cached_property
import os
from pathlib import Path
import re
from time import time
from unittest.mock import patch

import numpy as np
import torch

from research.llm_numerical_overnight_20261205 import task_d
from research.scientific_active_learning_agent_20261207.device_records import seal_device_contract, seal_refit_device
from research.scientific_active_learning_agent_20261207.provider_jobs import (
    REASONING_EFFORT, SHA256, canonical_bytes, job_identity, load_envelope,
)
from research.scientific_active_learning_agent_20261207.track_b_purellm import runner as comparison
from research.scientific_active_learning_agent_20261207.track_b_purellm.archive_stage import bind_l333
from research.scientific_active_learning_agent_20261207.track_c_quantitative_feedback import state as feedback
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import FrozenState
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, file_digest, once, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.response_schema import parse_response

from . import agent
from .agent import prepare_decision
from .tools import POLICY, TARGETS, Toolset

SEEDS = task_d.SEEDS
ROUNDS = 10
BEGIN = 333
B32 = 32
_ARCHIVED_PLAN_HASHES = {
    "a1-adaptive-887-r1-plan": "e942230b8e3d414e3eab1c78851f80b9cc8fa0afbbbad9468ec6d4b7343402af",
}


@contextmanager
def _stable_provider_binding(stage, outbox, route):
    """Stable internal stage, with one-field lineage replay only for the exact paid plan."""
    context = stage.context
    if context.round == 0:
        yield stage
        return
    messages = [stage.messages[0], {**stage.messages[1],
                "content": dumps(parse_response(stage.messages[1]["content"]), sort_keys=True)}]
    stage = replace(stage, messages=messages, binding={**stage.binding, "base_messages_sha256": digest(messages)})
    plan_id = f"a1-adaptive-{context.seed}-r{context.round}-plan"
    plan_path = outbox / plan_id / "request.json"
    if not plan_path.is_file():
        yield stage
        return
    frozen_bytes = plan_path.read_bytes()
    frozen, _, _, frozen_sha = load_envelope(plan_id, frozen_bytes, canonical=True)
    known_sha = _ARCHIVED_PLAN_HASHES.get(plan_id)
    if known_sha is not None and frozen_sha != known_sha:
        raise ValueError("frozen A1 planning bytes differ from the independently verified paid request")
    field = "scientific_source_sha256"
    saved_source = frozen["binding"].get(field, "")
    if not isinstance(saved_source, str) or not SHA256.fullmatch(saved_source):
        raise ValueError("frozen A1 plan has no valid scientific source stamp")
    reconstructed_source = digest(stage.binding)
    if reconstructed_source == saved_source:
        yield stage
        return
    verified_primary = False

    def publish_restored_request(path, request):
        nonlocal verified_primary
        if path.name != "request.json" or path.parent.parent != outbox:
            return once(path, request)
        identity = job_identity(path.parent.name)
        if (identity.method, identity.seed, identity.round) != ("A1", context.seed, context.round):
            raise ValueError("archived A1 plan cannot release another trajectory")
        binding = request.get("binding", {})
        if binding.get(field) != reconstructed_source:
            raise ValueError("A1 request does not match the reconstructed scientific stage")
        restored = {**request, "binding": {**binding, field: saved_source}}
        restored_bytes = canonical_bytes(restored)
        if path == plan_path:
            if restored_bytes != frozen_bytes:
                raise ValueError("rebuilt A1 plan differs beyond its scientific source stamp")
            paid = agent._bound_reply(plan_path.parent, restored, route)
            if (paid is None or paid["status"] != "completed"
                    or (paid.get("model_identity") or {}).get("reported_reasoning_effort") != REASONING_EFFORT):
                raise ValueError("an archived source stamp needs a complete reply to the exact frozen plan")
            verified_primary = True
        elif not verified_primary:
            raise ValueError("A1 final or repair requires the verified frozen planning request")
        once(path, restored)
        once(path.with_name("scientific_source_replay.json"), {
            "job_id": identity.name, "plan_request_sha256": frozen_sha,
            "request_sha256": file_digest(path), "frozen_scientific_source_sha256": saved_source,
            "reconstructed_scientific_source_sha256": reconstructed_source,
            "changed_field": f"binding.{field}", "test_truth_access_count": 0,
        })

    with patch.object(agent, "once", publish_restored_request):
        yield stage


class RoundNumerics:
    """Only immutable checkpoint and ordered label-free geometry enter these calls."""

    def __init__(self, trajectory, stage, fit):
        self.trajectory = trajectory
        self.fit = fit
        row_ids = stage.context.all_row_ids
        observed_aliases = {row_ids[alias]: alias for alias in stage.context.observed}
        candidate_aliases = {row_ids[alias]: alias for alias in stage.context.candidates}
        self.observed = [observed_aliases[row] for row in trajectory.context.ids(trajectory.labeled)]
        self.candidates = [candidate_aliases[row] for row in trajectory.context.ids(trajectory.pool)]
        self.positions = {alias: i for i, alias in enumerate(self.candidates)}

    @cached_property
    def gradient(self):
        return task_d._numeric(self.trajectory, self.fit)

    @cached_property
    def distances(self):
        state = self.trajectory
        latent = task_d.phase_integrity.checked_array(state.directory, self.fit, "latent")
        return task_d.build_fusion_geometry(state.context.data, latent, state.labeled, state.pool)

    @cached_property
    def measured_predictions(self):
        state = self.trajectory
        model = task_d.load_model(state.checkpoint(), self.fit["fit"]["checkpoint_state_hash"])
        predictions = task_d.cuda.predict(model, state.context, state.labeled)
        if predictions.shape != (len(self.observed), 6) or not np.isfinite(predictions).all():
            raise RuntimeError("current model responses differ from authorized ordered L")
        return {row: {"V1": float(value[1]), "V2": float(value[4])}
                for row, value in zip(self.observed, predictions, strict=True)}

    def ivr(self, proposal):
        bank, record = self.gradient
        recommended = record["positions"]
        prefix = [self.positions[alias] for alias in proposal] if proposal else recommended
        union = list(dict.fromkeys([*prefix, *recommended]))
        gain = task_d.BatchGain(bank, len(self.observed), union)
        original = gain(recommended)
        expected = record["audit"]["initial_risk"] - record["audit"]["final_risk"]
        if not np.isclose(original, expected, rtol=1e-8, atol=1e-10):
            raise RuntimeError("independent joint gain disagrees with the Current-U IVR implementation")
        cumulative = [gain(prefix[:i]) for i in range(1, len(prefix) + 1)]
        return {"batch_candidate_ids": [self.candidates[i] for i in recommended],
                "greedy_b32_gain": original, "evaluated_candidate_ids": [self.candidates[i] for i in prefix],
                "evaluated_joint_gain": cumulative[-1],
                "conditional_marginal_gains": np.diff([0.0, *cumulative]).tolist(),
                "proxy_units": "two-endpoint mean normalized posterior variance",
                "reference_support": len(self.candidates),
                "gradient_cache_reused": record["bank_reused"], "gradient_backend": record["backend"]}

    def coverage(self, proposal):
        candidates = [self.positions[alias] for alias in proposal]
        size = len(self.observed)
        result = {}
        for name in ("chemical", "latent"):
            matrix = getattr(self.distances, f"{name}_distances")[size:]
            before = matrix[:, :size].min(axis=1)
            after = np.minimum(before, matrix[:, [size + row for row in candidates]].min(axis=1)) if candidates else before
            result[name] = {"current_mean": float(before.mean()), "current_p95": float(np.percentile(before, 95)),
                            "with_proposal_mean": float(after.mean()), "with_proposal_p95": float(np.percentile(after, 95))}
        return result


def _past_decisions(trajectory):
    result = []
    for index in range(max(0, trajectory.round - 3), trajectory.round):
        root = trajectory.root / f"round_{index:02d}"
        path = root / "decision_memory.json"
        if not path.is_file():
            raise RuntimeError("completed round lacks its decision-memory record")
        memory = read(path)
        stamp = memory.pop("memory_sha256")
        if memory["round"] != index or stamp != digest(memory):
            raise RuntimeError("prior decision memory changed after refit")
        result.append(memory)
    return result


def _learning_state(trajectory, stage, fit):
    context = stage.context
    frozen = FrozenState(**read(trajectory.directory / "llm_state.json"))
    observed_alias = {context.all_row_ids[i]: i for i in context.observed}
    history = [{**batch, "records": [{**row, "id": observed_alias[row["candidate_id"]]}
                                    for row in batch["records"]]} for batch in frozen.history]
    return feedback.build_learning_state(
        context.candidates.values(), context.observed.values(), history,
        trajectory.context.preprocessing["target_scales"], checkpoint=fit["fit"]["checkpoint_sha256"],
    )


def _save_after_refit(trajectory, outgoing, stage, decision, report, next_fit, original_fit):
    current = task_d.load_model(trajectory.checkpoint(), next_fit["fit"]["checkpoint_state_hash"])
    refit = task_d.cuda.predict(current, trajectory.context, trajectory.labeled[-B32:])[:, [1, 4]]
    measured = trajectory.truth[-B32:]
    if refit.shape != measured.shape or not np.isfinite(refit).all():
        raise RuntimeError("refit predictions do not bind the acquired B32")
    observed = read(trajectory.directory / "observed_feedback.json")
    before = np.array([[row[f"pred_{t}_ml"] for t in TARGETS] for row in observed["records"]])
    scale = np.array([trajectory.context.preprocessing["target_scales"][t] for t in TARGETS])
    receipt = {"round": stage.context.round, "from_checkpoint": original_fit["fit"]["checkpoint_sha256"],
               "to_checkpoint": next_fit["fit"]["checkpoint_sha256"],
               "newly_acquired_support": len(observed["records"]),
               "prequential_rmse_ml_by_endpoint": dict(zip(TARGETS, np.sqrt(np.mean((before - measured) ** 2, axis=0)).tolist(), strict=True)),
               "refit_resubstitution_rmse_ml_by_endpoint": dict(zip(TARGETS, np.sqrt(np.mean((refit - measured) ** 2, axis=0)).tolist(), strict=True)),
               "prequential_combined_nrmse": float(np.sqrt(np.mean(((before - measured) / scale) ** 2))),
               "refit_resubstitution_combined_nrmse": float(np.sqrt(np.mean(((refit - measured) / scale) ** 2))),
               "refit_scope": "newly acquired training observations",
               "observed_feedback_sha256": file_digest(trajectory.directory / "observed_feedback.json")}
    once(outgoing / "quantitative_feedback.json", receipt)
    plan = read(outgoing / "scientific_plan.json")["plan"]
    clean = lambda value: re.sub(r"(?<![\w-])(?:[CO]-[0-9]+|T-[a-f0-9]+)(?![\w-])", "[prior evidence]", value)
    memory = {"round": stage.context.round, "bottleneck": clean(plan["bottleneck"]),
              "question": clean(plan["scientific_question"]), "scientific_strategy": clean(decision.plan["batch_strategy"]),
              "scientific_review": clean(decision.plan["batch_review"]),
              "tools": [call["tool_name"] for call in plan["tool_calls"]],
              "evidence_dispositions": [{k: clean(value) for k, value in row.items() if k != "receipt_id"}
                                        for row in report["evidence_review"]],
              "label_cost": B32, "tool_units": report["tool_units"],
              "feedback": {key: val for key, val in receipt.items() if key != "observed_feedback_sha256"}}
    once(outgoing / "decision_memory.json", {**memory, "memory_sha256": digest(memory)})


def _run_seed(args, seed, stage_a, route):
    trajectory = comparison.make_state(args, seed, stage_a)
    trajectory.restore(args.round)
    if trajectory.round != args.round:
        raise RuntimeError(f"seed {seed} is missing earlier sealed rounds")
    fit = trajectory.fit_current()
    directory = trajectory.directory
    scientific = task_d._stage_state(trajectory, args.data_root, fit)
    if args.round == 0:
        scientific = bind_l333(scientific, args.source, seed)
    numerics = RoundNumerics(trajectory, scientific, fit)
    tools = Toolset(scientific.context, _learning_state(trajectory, scientific, fit),
                    scientific.memory.hypothesis_view(observed=scientific.context.observed,
                                                     all_row_ids=scientific.context.all_row_ids),
                    ivr=numerics.ivr, geometry=numerics.coverage,
                    observed_predictions=lambda: numerics.measured_predictions)
    outbox = args.output / "outbox"
    with _stable_provider_binding(scientific, outbox, route) as stage:
        decision, report, status = prepare_decision(
            directory, outbox, stage, tools, route, prior_decisions=_past_decisions(trajectory),
        )
        scientific = stage
    if decision is None or args.mode == "stage":
        return {"status": status, "round": args.round, "fit_sha256": fit["fit"]["checkpoint_sha256"]}
    # Use the established immutable acquisition and label boundary. No code from the planner executes.
    record, memory = task_d._finalize(trajectory, scientific, fit, decision, report)
    selection = trajectory.select(fit)
    if selection["outgoing_ids"] != record["final_ids"]:
        raise RuntimeError("final selection does not match the validated B32")
    trajectory.reveal_next(selection)
    fit_path = trajectory.directory / "fit_receipt.json"
    new_fit = not fit_path.is_file()
    next_fit = trajectory.fit_current()
    if new_fit:
        seal_refit_device(args.output, fit_path, args.method, trajectory.seed, trajectory.round,
                          args.lease_root.name, args.hardware_parity)
    once(trajectory.directory / "memory.json", memory)
    previous = FrozenState(**read(directory / "llm_state.json"))
    measured_feedback = task_d._feedback(trajectory, scientific, decision, record["final_ids"])
    once(trajectory.directory / "observed_feedback.json", measured_feedback)
    if not (trajectory.directory / "llm_state.json").is_file():
        task_d._update_state(trajectory, args.data_root, previous, next_fit, measured_feedback)
    _save_after_refit(trajectory, directory, scientific, decision, report, next_fit, fit)
    sealed = {"status": "SEALED", "round": args.round, "active_labels": BEGIN + B32 * trajectory.round,
              "fit_sha256": next_fit["fit"]["checkpoint_sha256"], "main_fits": 1,
              "validation": next_fit["validation"], "test_truth_access_count": 0}
    once(directory / "sealed.json", sealed)
    return sealed


def _summary(output):
    status = {}
    for seed in SEEDS:
        root = output / "trajectories" / f"{POLICY}-{seed}"
        completed = [read(path) for path in sorted(root.glob("round_*/sealed.json"))]
        status[str(seed)] = {"completed_rounds": len(completed), "target_rounds": ROUNDS, "rounds": completed}
    return status


def _comparison_contract(args, packages, gpu):
    """Bind to the same P0 source, packages, refit software and L333 state as P1/H1."""
    route_path = args.source / "qualification_release.json"
    p0_path = args.source / "contract.json"
    route, p0 = read(route_path), read(p0_path)
    archives = {name: file_digest(Path(task_d.__file__).with_name(name)) for name in
                ("llm_protocol.py", "SCIENTIFIC_PROMPT.md", "fusion.py", "task_d.py")}
    if ((route["status"], route["model"], route["key_slot"], route["wire_mode"]) !=
            ("PASS", "gpt-6.2-astra", "key_01", "responses_stream")
            or p0["qualification_sha256"] != file_digest(route_path)
            or p0["code"] != archives or route["code"] != archives
            or p0["test_truth_access_count"] != 0 or p0["seeds"] != list(SEEDS)
            or p0["training_source"] != task_d.seq.code_hashes() or p0["packages"] != packages):
        raise RuntimeError("archived P0 route, common training software or cohort differs from A1")
    stage_path = args.stage_a / "queue_contract.json"
    stage_a = read(stage_path)
    task_d.v3.verify_frozen_config(stage_a)
    if args.mode == "advance":
        same_gpu = p0["gpu_uuid"] == gpu
        if not same_gpu and (args.hardware_parity is None or not comparison._parity_ok(args, gpu, p0)):
            raise RuntimeError("A1 advance requires the P0 GPU or the same five-seed L365 hardware parity as P1/H1")
        seal_device_contract(args.output, "hardware_admission.json", {"source_contract_sha256": file_digest(p0_path),
             "reference_gpu_uuid": p0["gpu_uuid"], "gpu_uuid": gpu,
             "basis": "same_P0_gpu" if same_gpu else "five_seed_P0_L365_replay",
             "hardware_parity_sha256": None if same_gpu else file_digest(args.hardware_parity),
             "training_source": p0["training_source"], "test_truth_access_count": 0})
    return stage_a, route, {"source_contract_sha256": file_digest(p0_path),
                            "qualification_sha256": file_digest(route_path), "source_stage_a_sha256": file_digest(stage_path),
                            "reference_gpu_uuid": p0["gpu_uuid"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("stage", "advance", "summary"), required=True)
    for key in ("output", "source", "data-root", "anchor-root", "stage-a", "lease-root", "hardware-parity"):
        parser.add_argument(f"--{key}", type=lambda value: Path(value).resolve(), required=key == "output")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--round", choices=range(ROUNDS), type=int, default=0)
    parser.add_argument("--seed", choices=SEEDS, type=int, action="append")
    parser.add_argument("--deadline-unix", type=int)
    args = parser.parse_args()
    if args.mode == "summary":
        print(task_d.llm.dumps(_summary(args.output)))
        return
    if any(getattr(args, key) is None for key in ("source", "data_root", "anchor_root", "stage_a", "lease_root", "deadline_unix")):
        parser.error("stage and advance require archived P0, the established training inputs and a worker deadline")
    if args.output.is_relative_to(args.source) or args.source.is_relative_to(args.output):
        parser.error("new outputs and historical Task D must be disjoint")
    args.method = POLICY
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    gpu = task_d.cuda.bind_cuda_before_runtime(args.gpu)
    if args.lease_root.name != gpu:
        raise RuntimeError("physical GPU lease does not match the active device")
    task_d.check_inputs()
    legacy = task_d.cuda.legacy_adapter()
    with (args.output / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with task_d.cuda.physical_gpu_lease(args.lease_root, args.gpu):
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            task_d.cuda.verified_cuda_uuid(device, gpu)
            if torch.cuda.get_device_capability(device) != (8, 0):
                raise RuntimeError("the common training protocol is qualified on A100")
            stage_a, release, comparison_source = _comparison_contract(args, packages, gpu)
            route = {key: release[key] for key in ("key_slot", "wire_mode")}
            seal_device_contract(args.output, "contract.json", {
                "policy": POLICY, "training_source": task_d.seq.code_hashes(),
                "software": {path.name: file_digest(path) for path in Path(__file__).parent.glob("*.py")
                             if not path.name.startswith("test_")},
                "feedback_source_sha256": file_digest(Path(feedback.__file__)),
                "packages": packages, "gpu_uuid": gpu, "common_budgets": list(range(BEGIN, 654, B32)),
                **comparison_source, "test_truth_access_count": 0,
            }, operational_file=Path(__file__).name)
            with legacy.cuda_adapter(device):
                for seed in args.seed or SEEDS:
                    result = ({"status": "PAUSED_FOR_DEADLINE", "round": args.round}
                              if time() + (150 if args.mode == "advance" else 0) >= args.deadline_unix
                              else _run_seed(args, seed, stage_a, route))
                    print(task_d.llm.dumps({"seed": seed, **result}), flush=True)


if __name__ == "__main__":
    main()
