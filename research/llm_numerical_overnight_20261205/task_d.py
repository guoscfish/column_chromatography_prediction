"""Stage, verify and advance one budget node of the three-arm D pilot."""

import argparse
import csv
from dataclasses import dataclass, replace
import fcntl
import gzip
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.active_learning_v2.scientist_full_delivery import encode_catalog
from src.qgeognn_al.active_learning_v2.scientist_selector import ReadOnlyCatalog
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json
from studies.active_learning.numerical_al_v2_20261127 import run_cuda as cuda
from studies.active_learning.numerical_al_v2_20261127.states import PREREG, check_inputs, load_model
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import admission, phase_integrity
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import run_v3 as v3
from studies.active_learning.numerical_al_v4_method_improvement_20261202 import run_v4 as v4
from studies.active_learning.numerical_al_v4_method_improvement_20261202.fusion import build_fusion_geometry
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.context_builder import read_legacy_cards
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import load_historical
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, once, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.trajectory import _next_snapshot

from . import llm_protocol as llm
from .fusion import BatchGain, select_constrained


SEEDS = (157, 887, 2357, 6101, 12203)
ARMS = {"A": "current_ivr", "B": "scientific_purellm", "C": "constrained_llm"}
MODEL = {"gpt-6.2-astra", "gpt-6.2-astra@effort:xhigh"}
PRED_COLUMNS = [f"{end}_{q}" for end in ("V1", "V2") for q in ("q10", "q50", "q90")]


def _numeric(state, fit):
    started = time.perf_counter()
    scale = np.array([state.context.preprocessing["target_scales"][end] for end in ("V1", "V2")])
    model = load_model(state.checkpoint(), fit["fit"]["checkpoint_state_hash"])
    config = cuda.CONFIG["acquisition"]["gradient"]
    key = (config["sketch_dimension"], state.seed + config["projection_seed_offset"])
    raw, reused, backend = cuda.current_gradient_bank(
        model, state.context, np.r_[state.labeled, state.pool], key, fit["fit"]["checkpoint_sha256"],
        cache_root=state.root.parents[2] / "gradient_cache",
    )
    bank = raw / scale[None, :, None]
    bank_seconds = time.perf_counter() - started
    ivr = select_gradient_ivr(bank, state.labeled, state.pool)
    receipt = {"positions": np.asarray(ivr["selected_candidate_positions"]).tolist(),
               "audit": ivr["audit"], "bank_reused": reused, "bank_seconds": bank_seconds,
               "selection_seconds": time.perf_counter() - started - bank_seconds, "backend": backend}
    return bank, receipt


@dataclass
class ScientificTrajectory(v4.PairedTrajectory):
    def acquisition(self, fit):
        root = self.directory
        executed = read(root / "executed_proposal.json")
        decision = root / "proposal_receipt.json"
        if (executed["proposal_receipt_sha256"] != sha256_file(decision)
                or executed["fit_checkpoint_sha256"] != fit["fit"]["checkpoint_sha256"]):
            raise RuntimeError("proposal or fit changed after the final batch was determined")
        artifacts = root / "acquisition_artifacts"
        artifacts.mkdir(exist_ok=True)
        ids = executed["final_ids"]
        positions = v3.b32_positions(ids, self.context.ids(self.pool))
        choice_path = artifacts / "selected_next_batch.csv"
        pd.DataFrame({"selection_order": range(32), "pool_position": positions,
                      "canonical_index": self.pool[positions], "sample_id": ids}).to_csv(choice_path, index=False)
        once(artifacts / "executed_batch.json", executed)
        once(artifacts / "proposal_receipt.json", read(decision))
        contract = {"method": self.method, "outer_seed": self.seed, "source_round": self.round,
                    "source_checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
                    "selected_ids_ordered_hash": stable_hash(ids), "audit": executed["audit"],
                    "files": v3.files_under(root, artifacts)}
        return ids, contract, []


def _initial_state(state, data_root, fit):
    initial = load_historical(data_root, state.seed, 0)
    if (set(initial.provenance["expected_observed"]) != set(state.context.ids(state.labeled))
            or set(initial.provenance["expected_candidates"]) != set(state.context.ids(state.pool))):
        raise RuntimeError("candidate packet does not bind the common L333 state")
    old_candidates, old_observed = read_legacy_cards(initial)
    model = load_model(state.checkpoint(), fit["fit"]["checkpoint_state_hash"])
    pred = cuda.predict(model, state.context, state.pool)
    if pred.shape != (len(state.pool), 6) or not np.isfinite(pred).all():
        raise RuntimeError("L333 candidate predictions do not bind the current U")
    candidates, observed = [], []
    for key, values in zip(state.context.ids(state.pool), pred, strict=True):
        base = {field: old_candidates[key][field] for field in ("id", "smiles", "conditions")}
        base.update({f"pred_{field}_ml": float(value) for field, value in zip(PRED_COLUMNS, values, strict=True)})
        base.update(pred_V1_ml=float(values[1]), pred_V2_ml=float(values[4]))
        candidates.append(base)
    for key, values in zip(state.context.ids(state.labeled), state.truth, strict=True):
        base = {field: old_observed[key][field] for field in ("id", "smiles", "conditions", "record_kind")}
        base.update(V1_ml=float(values[0]), V2_ml=float(values[1]))
        observed.append(base)
    catalog = ReadOnlyCatalog(candidates, observed, [], salt=f"task-d:{state.seed}:0")
    packet = {**initial.packet, **encode_catalog(catalog)}
    packet["packet_sha256"] = digest({key: val for key, val in packet.items() if key != "packet_sha256"})
    return replace(initial, checkpoint=fit["fit"]["checkpoint_sha256"], packet=packet, messages=[],
                   provenance={**initial.provenance, "checkpoint_state_sha256": fit["fit"]["checkpoint_state_hash"],
                               "ordered_L_sha256": stable_hash(state.context.ids(state.labeled)),
                               "ordered_U_sha256": stable_hash(state.context.ids(state.pool)),
                               "input_sha256": digest(packet)})


def _update_state(state, data_root, previous, fit, feedback):
    """Build the next packet using only the arm's ordered U predictions and just-revealed labels."""
    arm_root = state.directory
    model = load_model(state.checkpoint(), fit["fit"]["checkpoint_state_hash"])
    next_u, next_l = state.context.ids(state.pool), state.context.ids(state.labeled)
    pred = cuda.predict(model, state.context, state.pool)
    if pred.shape != (len(next_u), 6) or not np.isfinite(pred).all():
        raise RuntimeError("candidate prediction shape or value is invalid")
    with gzip.open(arm_root / "predictions.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", *PRED_COLUMNS])
        writer.writerows((key, *values) for key, values in zip(next_u, pred, strict=True))
    once(arm_root / "fit_audit.json", fit["fit"])
    new = _next_snapshot(previous, feedback, fit["fit"], arm_root, next_l, next_u)
    once(arm_root / "llm_state.json", vars(new))
    return new


def _stage_state(state, data_root, fit):
    if state.round == 0:
        path = state.directory / "llm_state.json"
        if not path.exists():
            once(path, vars(_initial_state(state, data_root, fit)))
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import FrozenState

    frozen = FrozenState(**read(state.directory / "llm_state.json"))
    if (frozen.seed, frozen.round, frozen.checkpoint) != (
        state.seed, state.round, fit["fit"]["checkpoint_sha256"],
    ) or set(frozen.provenance["expected_candidates"]) != set(state.context.ids(state.pool)):
        raise RuntimeError("scientific state and training state have different lineage")
    snapshot = read(state.directory / "memory.json") if state.round else None
    return llm.stage_proposal(data_root, frozen, endpoint_scales=state.context.preprocessing["target_scales"],
                              snapshot=snapshot)


def _job(output, seed, round_index, arm, stage, *, qualification=False):
    group = "shared" if round_index == 0 else arm
    name = f"d-{'qualification' if qualification else 'formal'}-{group}-{seed}-r{round_index}"
    directory = output / "outbox" / name
    request = {"job_id": name, "kind": "qualification" if qualification else "formal", "attempt": 0,
               "binding": stage.binding, "messages": stage.messages}
    once(directory / "request.json", request)
    return directory, request


def _response(directory, request_path, job_id):
    reconciled = directory / "reconciled_provider_reply.json"
    path = reconciled if reconciled.exists() else directory / "provider_reply.json"
    if not path.exists():
        return None
    reply = read(path)
    if reply.get("request_sha256") != sha256_file(request_path) or reply.get("job_id") != job_id:
        raise RuntimeError("provider receipt belongs to another request")
    return reply


def _decision(output, stage, seed, round_index, arm, *, qualification=False):
    directory, request = _job(output, seed, round_index, arm, stage, qualification=qualification)
    primary = _response(directory, directory / "request.json", request["job_id"])
    if primary is None:
        return None, None
    qualified_route = None if qualification else read(output / "qualification_release.json")

    def accepted_route(reply):
        return qualified_route is None or (
            reply.get("key_slot") == qualified_route["key_slot"]
            and reply.get("wire_mode") == qualified_route["wire_mode"]
        )

    attempt = primary
    if (primary.get("status") == "completed" and primary.get("model") in MODEL
            and primary.get("response_id") and accepted_route(primary)):
        decision = llm.assess_proposal(stage, primary.get("text", ""))
    else:
        reason = primary.get("status") if accepted_route(primary) else "unqualified_route"
        once(directory / "unavailable.json", {"job": request["job_id"], "status": reason})
        return None, None
    if not decision.valid:
        scope, messages = llm.repair_request(stage, decision)
        patch_dir = directory.with_name(directory.name + "-repair")
        patch = {**request, "job_id": patch_dir.name, "attempt": 1, "messages": messages}
        once(patch_dir / "request.json", patch)
        attempt = _response(patch_dir, patch_dir / "request.json", patch["job_id"])
        if attempt is None:
            return None, None
        if (attempt.get("status") != "completed" or attempt.get("model") not in MODEL
                or not attempt.get("response_id") or not accepted_route(attempt)):
            reason = attempt.get("status") if accepted_route(attempt) else "unqualified_route"
            once(directory / "unavailable.json", {"job": request["job_id"], "status": reason})
            return None, None
        decision = llm.assess_proposal(stage, attempt.get("text", ""), prior=decision, scope=scope)
    if not decision.valid:
        once(directory / "unavailable.json", {"job": request["job_id"], "errors": decision.errors})
        return None, None
    receipt = {**decision.receipt(), "job_id": attempt["job_id"], "response_id": attempt["response_id"],
               "request_sha256": attempt["request_sha256"], "model": attempt["model"], "usage": attempt.get("usage"),
               "wire_mode": attempt.get("wire_mode", "responses_json"), "key_slot": attempt.get("key_slot")}
    once(directory / "accepted_proposal.json", receipt)
    return decision, receipt


def _proposal_positions(state, stage, decision):
    positions = v3.b32_positions(decision.canonical_ids, state.context.ids(state.pool))
    pool_position = {row: index for index, row in enumerate(state.context.ids(state.pool))}
    result = []
    for slot, (position, choice) in enumerate(zip(positions, decision.plan["choices"], strict=True)):
        facts = [entry for entry in decision.comparisons if entry["slot"] == slot and entry["supported"]]
        peers = [pool_position[stage.context.all_row_ids[fact["reference_id"]]] for fact in facts
                 if fact["reference_kind"] == "candidate" and fact["requested_use"] in
                 {"single_factor", "model_contrast", "replicate", "model_repeat"}]
        result.append({"position": int(position), "candidate_id": choice["candidate_id"],
                       "sample_id": decision.canonical_ids[slot], "purpose": choice["reason"],
                       "hypothesis_id": choice["hypothesis_id"], "required_peers": peers, "evidence": facts})
    return result


def _finalize(state, stage, fit, decision, receipt, *, bank=None, numerical=None):
    root = state.directory
    receipt_path = root / "proposal_receipt.json"
    once(receipt_path, receipt)
    memory_path = root / "next_memory.json"
    executed_path = root / "executed_proposal.json"
    if executed_path.exists():
        return read(executed_path), read(memory_path)
    final_ids = decision.canonical_ids
    audit = {}
    if numerical is not None:
        start = time.perf_counter()
        data = state.context.data
        latent = phase_integrity.checked_array(root, fit, "latent")
        geometry = build_fusion_geometry(data, latent, state.labeled, state.pool)
        n_labeled = len(state.labeled)
        proposals = _proposal_positions(state, stage, decision)
        saved_ivr_audit = numerical["audit"]
        official_gain = saved_ivr_audit["initial_risk"] - saved_ivr_audit["final_risk"]
        audit = select_constrained(
            bank, n_labeled, numerical["positions"], proposals, official_gain=official_gain,
            geometry={"latent": geometry.latent_distances[n_labeled:],
                      "chemical": geometry.chemical_distances[n_labeled:]},
            observed_molecules=data.iloc[state.labeled].canonical_smiles,
            pool_molecules=dict(enumerate(data.iloc[state.pool].canonical_smiles)),
        )
        audit.update(numerical=numerical, recomputation_seconds=time.perf_counter() - start)
        final_ids = state.context.ids(state.pool[audit["batch"]])
        for row in audit["candidates"]:
            if "outgoing_position" in row:
                row["outgoing_sample_id"] = state.context.ids(state.pool[[row["outgoing_position"]]])[0]
    elif state.round == 0 and bank is not None:
        positions = v3.b32_positions(final_ids, state.context.ids(state.pool)).tolist()
        audit["same_state_batch_gain"] = BatchGain(bank, len(state.labeled), positions)(positions)
    memory = llm.memory_after_final(stage, decision, final_ids)
    record = {"final_ids": final_ids, "proposal_receipt_sha256": sha256_file(receipt_path),
              "fit_checkpoint_sha256": fit["fit"]["checkpoint_sha256"], "audit": audit}
    once(memory_path, memory)
    once(executed_path, record)
    return record, memory


def _feedback(state, stage, decision, selected_ids):
    cards = {stage.context.all_row_ids[alias]: (alias, card) for alias, card in stage.context.candidates.items()}
    choices = {choice["candidate_id"]: choice for choice in decision.plan["choices"]}
    records = []
    for key, actual in zip(selected_ids, state.truth[-32:], strict=True):
        alias, card = cards[key]
        choice = choices.get(alias)
        record = {"candidate_id": key, "source": "LLM" if choice else "IVR",
                  "reason": choice["reason"] if choice else "Retained Current-U Gradient-IVR row.",
                  "hypothesis_id": choice["hypothesis_id"] if choice else None}
        for index, endpoint in enumerate(("V1", "V2")):
            before, measured = card[f"pred_{endpoint}_q50_ml"], float(actual[index])
            record.update({f"pred_{endpoint}_ml": before, f"true_{endpoint}_ml": measured,
                           f"error_{endpoint}_ml": before - measured})
        records.append(record)
    return {"seed": state.seed, "round": stage.context.round, "method": state.method,
            "checkpoint_sha256": stage.context.checkpoint, "records": records}


def _advance(state, data_root, stage, fit, decision, receipt, *, bank=None, numerical=None):
    outgoing_root = state.directory
    executed, memory = _finalize(state, stage, fit, decision, receipt, bank=bank, numerical=numerical)
    selection = state.select(fit)
    if selection["outgoing_ids"] != executed["final_ids"]:
        raise RuntimeError("selection receipt differs from the scientifically accepted final batch")
    state.reveal_next(selection)
    next_fit = state.fit_current()
    once(state.directory / "memory.json", memory)
    if state.round < 3 and not (state.directory / "llm_state.json").exists():
        from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import FrozenState

        previous = FrozenState(**read(outgoing_root / "llm_state.json"))
        feedback = _feedback(state, stage, decision, executed["final_ids"])
        once(state.directory / "observed_feedback.json", feedback)
        _update_state(state, data_root, previous, next_fit, feedback)
    return next_fit


def _make_state(args, context, admitted, arm):
    cls = v4.PairedTrajectory if arm == "A" else ScientificTrajectory
    return cls(ARMS[arm], context, args.output / "phase_D" / "rounds" / f"{arm}-{context.seed}",
               args.anchor_root, admitted, 0, {})


def _run(args, packages, gpu_uuid):
    output = args.output
    stage_a = read(args.stage_a / "queue_contract.json")
    v3.verify_frozen_config(stage_a)
    code = {name: sha256_file(Path(__file__).with_name(name))
            for name in ("llm_protocol.py", "SCIENTIFIC_PROMPT.md", "fusion.py", "task_d.py")}
    if args.mode != "preflight":
        qualification = read(output / "qualification_release.json")
        if qualification["code"] != code or qualification["status"] != "PASS":
            raise RuntimeError("live qualification does not match the frozen scientific protocol and fusion controller")
        once(output / "contract.json", {"study": "Task D constrained LLM", "seeds": list(SEEDS),
             "budgets": [333, 365, 397, 429], "arms": ARMS, "gpu_uuid": gpu_uuid, "packages": packages,
             "qualification_sha256": sha256_file(output / "qualification_release.json"), "code": code,
             "training_source": seq.code_hashes(), "test_truth_access_count": 0})
    results = {}
    for seed in SEEDS:
        context = seq.SequentialSeedContext(seed, admission.formal_partition(seed), output / "contexts" / str(seed), PREREG)
        admitted = v4.admit_origin(args, context, "common", 0, stage_a)
        states = {arm: _make_state(args, context, admitted, arm) for arm in ARMS}
        for state in states.values():
            # Restore only transitions preceding the requested source node. Replay of the current
            # node below finishes any interrupted state/feedback write after a valid fit.
            state.restore(args.round)
            if state.round != args.round:
                raise RuntimeError(f"seed {seed} is missing earlier committed rounds")
        fits = {arm: state.fit_current() for arm, state in states.items()}
        baseline, pure, hybrid = (states[key] for key in ARMS)
        seed_status = {arm: "STAGED" for arm in ARMS}
        if args.mode in ("preflight", "stage"):
            baseline_path = hybrid.directory / "original_ivr.json"
            if not baseline_path.exists():
                _, numerical = _numeric(hybrid, fits["C"])
                once(baseline_path, {"checkpoint": fits["C"]["fit"]["checkpoint_sha256"],
                     "pool": hybrid.round_identity()["pool_ids_hash"], **numerical})
            if args.round == 0:
                request_stage = _stage_state(pure, args.data_root, fits["B"])
                if args.mode == "stage":
                    _job(output, seed, args.round, "B", request_stage)
            else:
                for arm in ("B", "C"):
                    _job(output, seed, args.round, arm, _stage_state(states[arm], args.data_root, fits[arm]))
        else:
            prepared = read(hybrid.directory / "original_ivr.json")
            bank, replay = _numeric(hybrid, fits["C"])
            if (prepared["checkpoint"] != fits["C"]["fit"]["checkpoint_sha256"]
                    or prepared["pool"] != hybrid.round_identity()["pool_ids_hash"]
                    or prepared["positions"] != replay["positions"]
                    or not np.isclose(prepared["audit"]["final_risk"], replay["audit"]["final_risk"], rtol=1e-10, atol=1e-12)):
                raise RuntimeError("the original numerical B32 differs from its preproposal seal")
            numerical = {**prepared, "replay_seconds": replay["bank_seconds"] + replay["selection_seconds"]}
            if args.round == 0 and (baseline.round_identity()["labeled_ids_hash"] != hybrid.round_identity()["labeled_ids_hash"]
                                   or baseline.round_identity()["pool_ids_hash"] != hybrid.round_identity()["pool_ids_hash"]
                                   or fits["A"]["fit"]["checkpoint_sha256"] != fits["C"]["fit"]["checkpoint_sha256"]):
                raise RuntimeError("shared L333 numerical state differs across arms")
            staged = {arm: _stage_state(states[arm], args.data_root, fits[arm]) for arm in ("B", "C")}
            if args.round == 0 and staged["B"].binding != staged["C"].binding:
                raise RuntimeError("first-round scientific proposals do not share the same state")
            decisions = {arm: _decision(output, staged[arm], seed, args.round, arm) for arm in ("B", "C")}
            if args.round == 0 and decisions["B"][1] != decisions["C"][1]:
                raise RuntimeError("shared scientific proposal differs between the L333 arms")
            if all(decision is not None for decision, _ in decisions.values()):
                baseline.step()
                seed_status["A"] = "SEALED"
                for arm in ("B", "C"):
                    decision, receipt = decisions[arm]
                    _advance(states[arm], args.data_root, staged[arm], fits[arm], decision, receipt,
                             bank=bank if arm == "C" or args.round == 0 else None,
                             numerical=numerical if arm == "C" else None)
                    seed_status[arm] = "SEALED"
            else:
                for arm, (decision, _) in decisions.items():
                    seed_status[arm] = "WAITING_FOR_PARTNER" if decision else "WAITING_FOR_PROPOSAL"
                seed_status["A"] = "WAITING_FOR_PARTNER"
        results[str(seed)] = seed_status
        atomic_json(output / "status.json", {"mode": args.mode, "round": args.round, "gpu_uuid": gpu_uuid,
                    "status": "PARTIAL", "progress": results, "test_truth_access_count": 0})
    all_sealed = all(mark == "SEALED" for arms in results.values() for mark in arms.values())
    status = "COMPLETE" if all_sealed and args.round == 2 else "NODE_COMPLETE" if all_sealed else "PARTIAL"
    atomic_json(output / "status.json", {"mode": args.mode, "round": args.round, "gpu_uuid": gpu_uuid,
                "status": status, "progress": results, "test_truth_access_count": 0})
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "data-root", "anchor-root", "stage-a", "lease-root"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--mode", choices=("preflight", "stage", "advance"), required=True)
    parser.add_argument("--round", type=int, choices=range(3), required=True)
    args = parser.parse_args()
    if args.mode == "preflight" and args.round != 0:
        parser.error("preflight is restricted to the common L333 state")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    gpu_uuid = cuda.bind_cuda_before_runtime(args.gpu)
    if args.lease_root.name != gpu_uuid:
        raise RuntimeError("the physical GPU lease is bound to a different device")
    check_inputs()
    args.output.mkdir(parents=True, exist_ok=True)
    legacy = cuda.legacy_adapter()
    with (args.output / ".worker.lock").open("a") as worker_lock:
        fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with cuda.physical_gpu_lease(args.lease_root, args.gpu):
            _, packages = legacy.frozen_inputs()
            device = legacy.configure_device()
            cuda.verified_cuda_uuid(device, gpu_uuid)
            if torch.cuda.get_device_capability(device) != (8, 0):
                raise RuntimeError("the study is qualified on an A100")
            with legacy.cuda_adapter(device):
                print(_run(args, packages, gpu_uuid), flush=True)


if __name__ == "__main__":
    main()
