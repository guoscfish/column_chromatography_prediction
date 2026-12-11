"""Offline bridge between verified Current-U IVR transitions and frozen A7/M2."""
import csv
from dataclasses import asdict, dataclass, replace
import gzip
import json
from pathlib import Path

import numpy as np

from research.llm_numerical_overnight_20261205 import llm_protocol as scientific
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import phase_integrity
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.context_builder import read_legacy_cards
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import FrozenState
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.memory_manager import MemoryManager
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, file_digest, once, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.trajectory import _next_snapshot

SWITCH_SCHEMA = "4g-scientific-b32-switch-v1"
NUMERICAL_METHOD = "current_ivr"
NUMERICAL_REASON = "Selected by Current-U Gradient-IVR."
ANCHOR_BUDGET = 333
CANDIDATE_PREDICTIONS = "predictions.csv.gz"
QUANTILES = ("V1_q10", "V1_q50", "V1_q90", "V2_q10", "V2_q50", "V2_q90")
SKETCH_DIMENSION = 512


@dataclass(frozen=True)
class VerifiedRound:
    selected_ids: tuple
    next_l: tuple
    next_u: tuple
    fit: dict
    predictions: np.ndarray
    artifacts_sha256: dict


def _fit_support(directory, fit, ids, round_index, seed, *, method=None):
    fit_details = fit["fit"]
    roles = {}
    for key, artifact in (("labeled", "labeled_indices"), ("pool", "unlabeled_indices")):
        indices = phase_integrity.checked_array(directory, fit, artifact)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= len(ids)):
            raise ValueError("fit support contains invalid canonical indices")
        if stable_hash(ids[indices].tolist()) != fit[f"{key}_ids_hash"]:
            raise ValueError("fit ordered support does not match its receipt")
        roles[key] = indices
    labeled, pool = roles["labeled"], roles["pool"]
    budget = ANCHOR_BUDGET + scientific.BATCH_SIZE * round_index
    checkpoint = file_digest(directory / "model/best.pt")
    if (fit["seed"] != seed or fit["round"] != round_index or fit["active_labels"] != budget
            or len(labeled) != budget or len(np.unique(np.r_[labeled, pool])) != len(labeled) + len(pool)
            or fit.get("test_truth_access_count") != 0
            or fit_details["checkpoint_sha256"] != checkpoint
            or fit["files"].get("model/best.pt") != checkpoint
            or (method is not None and fit["method"] != method)):
        raise ValueError("invalid fit identity, support, or checkpoint")
    return labeled, pool


def _verify_numerical_round(state, source_dir, destination_dir, canonical_ids, ordered_l_sha256, ordered_u_sha256):
    """Validate the original V4 receipt chain before asking for revealed truth."""
    ids = np.asarray(canonical_ids)
    if ids.ndim != 1 or ids.dtype.kind != "U" or len(set(ids)) != len(ids):
        raise ValueError("canonical ID mapping must be an ordered sequence of unique strings")
    source_fit = source_dir / "fit_receipt.json"
    destination_fit = destination_dir / "fit_receipt.json"
    selection_path = source_dir / "selection_receipt.json"
    reveal_path = source_dir / "reveal_receipt.json"
    start, end = read(source_fit), read(destination_fit)
    selected = read(selection_path)

    labeled, pool = _fit_support(source_dir, start, ids, state.round, state.seed, method=NUMERICAL_METHOD)
    next_l, next_u = _fit_support(destination_dir, end, ids, state.round + 1, state.seed, method=NUMERICAL_METHOD)
    if (start["fit"]["checkpoint_sha256"] != state.checkpoint
            or start["labeled_ids_hash"] != ordered_l_sha256
            or start["pool_ids_hash"] != ordered_u_sha256
            or state.provenance.get("ordered_L_sha256", ordered_l_sha256) != ordered_l_sha256
            or state.provenance.get("ordered_U_sha256", ordered_u_sha256) != ordered_u_sha256
            or any(start["fit"][name] != end["fit"][name] for name in ("initialization_seed", "initialization_hash"))
            or sorted(ids[labeled].tolist()) != state.provenance["expected_observed"]
            or sorted(ids[pool].tolist()) != state.provenance["expected_candidates"]):
        raise ValueError("numerical source does not match the current scientific state")

    identity = {name: start[name] for name in ("method", "seed", "round", "active_labels",
                                                "labeled_ids_hash", "pool_ids_hash", "test_truth_access_count")}
    moved_l, remaining_u, _ = phase_integrity.verify_transition(
        source_dir, {}, identity, source_fit, labeled, pool, ids, None,
    )
    if not (np.array_equal(next_l, moved_l) and np.array_equal(next_u, remaining_u)):
        raise ValueError("numerical destination does not match the verified ordered transition")
    contract = selected["acquisition_contract"]
    expected = {
        "method": NUMERICAL_METHOD, "outer_seed": state.seed, "source_round": state.round,
        "source_checkpoint_sha256": state.checkpoint,
        "source_checkpoint_state_hash": start["fit"]["checkpoint_state_hash"],
        "ordered_labeled_ids_hash": start["labeled_ids_hash"],
        "ordered_pool_ids_hash": start["pool_ids_hash"],
        "ordered_reference_ids_hash": start["pool_ids_hash"],
    }
    if any(contract.get(name) != value for name, value in expected.items()):
        raise ValueError("Current-U acquisition binds a different model or L/U order")
    bank_name = "acquisition_artifacts/gradient_bank.npy"
    bank_digest = file_digest(source_dir / bank_name)
    if bank_digest != contract["files"].get(bank_name) or bank_digest != selected["files"].get(bank_name):
        raise ValueError("Current-U acquisition gradient bank hash changed")
    bank = np.load(source_dir / bank_name, mmap_mode="r", allow_pickle=False)
    if bank.shape != (len(labeled) + len(pool), 2, SKETCH_DIMENSION) or bank.dtype.kind != "f":
        raise ValueError("gradient bank dimensions differ from the Current-U dual-output CountSketch")

    predictions_path = source_dir / "selected_predictions.npy"
    predictions_sha = file_digest(predictions_path)
    if predictions_sha != selected["files"].get(predictions_path.name):
        raise ValueError("acquisition-time predictions differ from the selection receipt")
    q50 = np.load(predictions_path, allow_pickle=False)
    if q50.shape != (scientific.BATCH_SIZE, 6) or not np.isfinite(q50).all():
        raise ValueError("invalid V1/V2 acquisition-time quantiles")

    return VerifiedRound(
        tuple(selected["outgoing_ids"]), tuple(ids[next_l].tolist()), tuple(ids[next_u].tolist()),
        end["fit"], q50[:, [1, 4]],
        {"source_fit": file_digest(source_fit), "selection": file_digest(selection_path),
         "reveal": file_digest(reveal_path), "destination_fit": file_digest(destination_fit),
         "predictions": predictions_sha, "bank": bank_digest},
    )


def _numeric_memory_round(history):
    """Provide the required physical round coordinates without recording a scientific plan."""
    return {
        "round": history["round"], "checkpoint_sha256": history["checkpoint_sha256"],
        "plan_sha256": digest({"schema": SWITCH_SCHEMA, "numerical": history["artifacts_sha256"]}),
        "selected": [{"sample_id": item["candidate_id"]} for item in history["records"]],
        "hypothesis_updates": [], "batch_strategy": NUMERICAL_REASON,
        "feedback_interpretation": "", "batch_review": "",
    }


def _prior_memory(state, memory):
    if (state.round == 0) != (memory is None) or len(state.history) != state.round:
        raise ValueError("M2 must match the current branch history")
    manager = (MemoryManager(state.seed) if memory is None
               else MemoryManager.from_snapshot(memory, seed=state.seed))
    snapshot = manager.snapshot()
    rounds = snapshot["rounds"]
    if set(rounds) != set(map(str, range(state.round))):
        raise ValueError("M2 rounds do not cover the current branch history")
    seen = set()
    scientific_updates = {hypothesis["last_updated_round"]
                          for versions in snapshot["hypotheses"].values() for hypothesis in versions}
    for index, history in enumerate(state.history):
        entry = rounds[str(index)]
        ids = [row["candidate_id"] for row in history["records"]]
        if (history["seed"] != state.seed or history["round"] != index
                or entry["checkpoint_sha256"] != history["checkpoint_sha256"]
                or [row["sample_id"] for row in entry["selected"]] != ids
                or len(ids) != scientific.BATCH_SIZE or len(set(ids)) != len(ids) or seen.intersection(ids)):
            raise ValueError("M2 does not match the ordered branch history")
        seen.update(ids)
        if history["method"] == NUMERICAL_METHOD:
            if (history.get("switch_schema") != SWITCH_SCHEMA or entry != _numeric_memory_round(history)
                    or index in scientific_updates
                    or any((row["source"], row["reason"], row["hypothesis_id"])
                           != ("IVR", NUMERICAL_REASON, None) for row in history["records"])):
                raise ValueError("numerical history contains invalid scientific provenance")
        elif (entry["batch_strategy"] == NUMERICAL_REASON
              or any(row["source"] != "LLM" for row in history["records"])):
            raise ValueError("scientific history contains incompatible acquisition provenance")
    return snapshot


def _validate_candidate_predictions(path, ordered_ids):
    predictions = []
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["sample_id", *QUANTILES]:
            raise ValueError("candidate prediction columns differ from the authorized projection")
        for expected, row in zip(ordered_ids, reader, strict=True):
            values = [float(value) for value in row[1:]]
            if len(row) != 7 or row[0] != expected or not np.isfinite(values).all():
                raise ValueError("candidate predictions differ from the destination U")
            predictions.append(values)
    return predictions


def _numeric_history(state, verified, read_revealed):
    observed = np.asarray(read_revealed(verified.selected_ids), dtype=float)
    if observed.shape != verified.predictions.shape or not np.isfinite(observed).all():
        raise ValueError("revealed results do not match the ordered B32 V1/V2 support")
    records = []
    for sample_id, premeasurement, measured in zip(verified.selected_ids, verified.predictions, observed, strict=True):
        record = {"candidate_id": sample_id, "source": "IVR", "reason": NUMERICAL_REASON, "hypothesis_id": None}
        for target, pre, actual in zip(("V1", "V2"), premeasurement, measured, strict=True):
            record.update({f"pred_{target}_ml": float(pre), f"true_{target}_ml": float(actual),
                           f"error_{target}_ml": float(pre - actual)})
        records.append(record)
    return {"seed": state.seed, "round": state.round, "checkpoint_sha256": state.checkpoint,
            "method": NUMERICAL_METHOD, "records": records, "switch_schema": SWITCH_SCHEMA,
            "artifacts_sha256": verified.artifacts_sha256}


def advance_numeric(path, *, branch, state, memory, source_dir, destination_dir, canonical_ids,
                    ordered_l_sha256, ordered_u_sha256, predictions_dir, predictions_sha256, read_revealed):
    """Seal a numerical round and return its next scientific state and M2 snapshot.

    The host supplies the canonical identity projection, admitted source L/U
    order hashes, and an arm-local reader for already revealed observations. The
    reader receives exactly the verified B32 IDs and returns ordered V1/V2
    measurements. The bridge never accesses a label table or submits requests.
    The prediction workspace uses the destination checkpoint and original Task D
    candidate prediction format.
    """
    if not isinstance(branch, str) or not branch:
        raise ValueError("an explicit branch name is required")
    snapshot = _prior_memory(state, memory)
    verified = _verify_numerical_round(state, Path(source_dir), Path(destination_dir), canonical_ids,
                                       ordered_l_sha256, ordered_u_sha256)
    pred_path = Path(predictions_dir) / CANDIDATE_PREDICTIONS
    fit_audit_path = pred_path.with_name("fit_audit.json")
    if file_digest(pred_path) != predictions_sha256 or read(fit_audit_path) != verified.fit:
        raise ValueError("candidate predictions are not bound to the destination fit")
    binding = {"schema": SWITCH_SCHEMA, "branch": branch, "state_sha256": digest(asdict(state)),
               "source_memory_sha256": snapshot["snapshot_sha256"],
               "artifacts_sha256": verified.artifacts_sha256, "candidate_predictions_sha256": predictions_sha256,
               "candidate_fit_audit_sha256": file_digest(fit_audit_path)}

    def recover():
        record = read(path)
        stored = {key: value for key, value in record.items() if key != "transition_sha256"}
        if stored["binding"] != binding or digest(stored) != record["transition_sha256"]:
            raise ValueError("sealed switch transition differs from the current branch or artifacts")
        next_state = FrozenState(**stored["state"])
        _prior_memory(next_state, stored["memory"])
        return next_state, stored["memory"]

    path = Path(path)
    if path.exists():
        return recover()

    read_legacy_cards(state)
    _validate_candidate_predictions(pred_path, verified.next_u)
    history = _numeric_history(state, verified, read_revealed)
    next_state = _next_snapshot(state, history, verified.fit, pred_path.parent,
                                list(verified.next_l), list(verified.next_u))
    next_state = replace(next_state, provenance={
        **next_state.provenance, "ordered_L_sha256": stable_hash(list(verified.next_l)),
        "ordered_U_sha256": stable_hash(list(verified.next_u)), "switch_binding_sha256": digest(binding),
    })
    snapshot.pop("snapshot_sha256")
    snapshot["rounds"][str(state.round)] = _numeric_memory_round(history)
    snapshot["snapshot_sha256"] = digest(snapshot)
    _prior_memory(next_state, snapshot)
    sealed = {"binding": binding, "state": asdict(next_state), "memory": snapshot}
    once(path, {**sealed, "transition_sha256": digest(sealed)})
    return recover()


def _archived_numeric_packet(anchor, observed, candidates, history, verified, final_predictions):
    """Encode one actual endpoint, preserving each authorized premeasurement observation."""
    from src.qgeognn_al.active_learning_v2.scientist_full_delivery import encode_catalog
    from src.qgeognn_al.active_learning_v2.scientist_selector import ReadOnlyCatalog

    card_identity = ("id", "smiles", "conditions")
    acquired = {row["candidate_id"]: row for step in history for row in step["records"]}
    require_l = set(observed) | set(acquired)
    require_u = candidates.keys() - acquired.keys()
    if set(verified.next_l) != require_l or set(verified.next_u) != require_u:
        raise ValueError("archived acquisition history does not cover the endpoint L/U")
    current_candidates = []
    for sample_id, values in zip(verified.next_u, final_predictions, strict=True):
        card = {field: candidates[sample_id][field] for field in card_identity}
        card.update({f"pred_{field}_ml": value for field, value in zip(QUANTILES, values, strict=True)})
        card.update(pred_V1_ml=values[1], pred_V2_ml=values[4])
        current_candidates.append(card)
    current_observed = []
    for sample_id in verified.next_l:
        if sample_id in acquired:
            prior = acquired[sample_id]
            card = {field: candidates[sample_id][field] for field in card_identity}
            card["record_kind"] = "acquired_with_premeasurement_prediction"
            for target in ("V1", "V2"):
                card[f"{target}_ml"] = prior[f"true_{target}_ml"]
                card[f"premeasurement_prediction_{target}_ml"] = prior[f"pred_{target}_ml"]
                card[f"premeasurement_error_{target}_ml"] = prior[f"error_{target}_ml"]
        else:
            card = {field: observed[sample_id][field]
                    for field in (*card_identity, "V1_ml", "V2_ml", "record_kind")}
        current_observed.append(card)
    round_index = len(history)
    catalog = ReadOnlyCatalog(current_candidates, current_observed, [],
                              salt=f"pure-llm-v3:{anchor.seed}:{round_index}")
    packet = {
        "seed": anchor.seed, "round": round_index, "study_version": "pure_llm_v3",
        "active_label_count": len(current_observed), "selection_count": scientific.BATCH_SIZE,
        "objective": "overall Row V1/V2 predictive accuracy after retraining", "validation_test_records": 0,
        "delivery": "all_candidates_one_request", "candidate_count": len(current_candidates),
        "observed_count": len(current_observed), **encode_catalog(catalog),
        "memory": {"previous_hypotheses": [], "previous_feedback_interpretation": "",
                   "previous_batch_rationale": "", "previous_selected_ids": list(acquired),
                   "recent_outcomes": [], "high_error_measured_examples": [], "memory_policy": "V3 host memory"},
    }
    packet["packet_sha256"] = digest(packet)
    return packet


def restore_numeric_origin(anchor, archive_root, canonical_ids, *, archive_admission, predictions_path,
                           prediction_binding, read_revealed):
    """Build the original Task D numerical L429 state from one final ordered U projection.

    The supplied archive admission entry must bind the GPFS-inspected Task D A
    fits. The caller supplies a checkpoint-bound prediction receipt and an
    arm-local reader for previously revealed rows. This function never fits,
    reads raw label tables, opens a network connection or stages a request.
    """
    if (anchor.round != 0 or anchor.history or anchor.seed != archive_admission.get("seed")
            or archive_admission.get("origin") != "N" or archive_admission.get("task_d_arm") != "A"
            or archive_admission.get("archive_status") != "VERIFIED"):
        raise ValueError("the L333 anchor and verified numerical admission must identify the same seed")
    anchor_packet = {key: value for key, value in anchor.packet.items() if key != "packet_sha256"}
    if (digest(anchor_packet) != anchor.packet["packet_sha256"]
            or (anchor_packet["seed"], anchor_packet["round"], anchor_packet["validation_test_records"])
            != (anchor.seed, 0, 0)):
        raise ValueError("shared L333 scientific packet hash or data boundary changed")
    original_candidates, original_observed = read_legacy_cards(anchor)
    if any(row["record_kind"] != "initial_L333" for row in original_observed.values()):
        raise ValueError("shared L333 scientific packet contains post-acquisition observations")
    archive_root = Path(archive_root)
    checked = []
    archived_nodes = archive_admission["task_d_fit_nodes"]
    identity = anchor
    for index in range(3):
        before = archived_nodes[str(ANCHOR_BUDGET + scientific.BATCH_SIZE * index)]
        after = archived_nodes[str(ANCHOR_BUDGET + scientific.BATCH_SIZE * (index + 1))]
        verified = _verify_numerical_round(
            identity, archive_root / f"round_{index:02d}", archive_root / f"round_{index + 1:02d}",
            canonical_ids, before["ordered_l_sha256"], before["ordered_u_sha256"],
        )
        if (verified.artifacts_sha256["source_fit"] != before["fit_receipt_sha256"]
                or verified.artifacts_sha256["destination_fit"] != after["fit_receipt_sha256"]
                or identity.checkpoint != before["checkpoint_sha256"]
                or verified.fit["checkpoint_sha256"] != after["checkpoint_sha256"]
                or stable_hash(list(verified.next_l)) != after["ordered_l_sha256"]
                or stable_hash(list(verified.next_u)) != after["ordered_u_sha256"]):
            raise ValueError("historical numerical transition differs from the verified GPFS admission")
        checked.append((identity, verified))
        provenance = {**identity.provenance, "expected_observed": sorted(verified.next_l),
                      "expected_candidates": sorted(verified.next_u),
                      "ordered_L_sha256": after["ordered_l_sha256"], "ordered_U_sha256": after["ordered_u_sha256"]}
        identity = replace(identity, round=index + 1, checkpoint=after["checkpoint_sha256"], provenance=provenance)

    predictions_path = Path(predictions_path)
    endpoint = archived_nodes["429"]
    expected_prediction_binding = {
        "checkpoint_sha256": endpoint["checkpoint_sha256"], "ordered_u_sha256": endpoint["ordered_u_sha256"],
        "predictions_sha256": file_digest(predictions_path),
    }
    if prediction_binding != expected_prediction_binding:
        raise ValueError("final candidate predictions differ from their checkpoint or ordered U")
    final_predictions = _validate_candidate_predictions(predictions_path, verified.next_u)
    history = [_numeric_history(predecessor, transition, read_revealed) for predecessor, transition in checked]
    packet = _archived_numeric_packet(anchor, original_observed, original_candidates, history, verified,
                                      final_predictions)
    provenance = {
        "split_sha256": anchor.provenance["split_sha256"],
        "expected_observed": sorted(verified.next_l), "expected_candidates": sorted(verified.next_u),
        "ordered_L_sha256": endpoint["ordered_l_sha256"], "ordered_U_sha256": endpoint["ordered_u_sha256"],
        "checkpoint_state_sha256": verified.fit["checkpoint_state_hash"],
        "input_sha256": digest(packet), "switch_binding_sha256": digest({
            "schema": SWITCH_SCHEMA, "anchor_sha256": digest(asdict(anchor)),
            "prediction_binding": prediction_binding,
            "numerical_rounds": [item["artifacts_sha256"] for item in history],
        }),
    }
    state = replace(identity, packet=packet, history=history, messages=[], provenance=provenance)
    snapshot = MemoryManager(anchor.seed).snapshot()
    snapshot.pop("snapshot_sha256")
    snapshot["rounds"] = {str(step["round"]): _numeric_memory_round(step) for step in history}
    snapshot["snapshot_sha256"] = digest(snapshot)
    read_legacy_cards(state)
    _prior_memory(state, snapshot)
    return state, snapshot


def stage_scientific(root, state, *, endpoint_scales, memory):
    """Retain the Task D prompt and validators, with explicit observed batch provenance."""
    _prior_memory(state, memory)
    stage = scientific.stage_proposal(root, state, endpoint_scales=endpoint_scales, snapshot=memory)
    numerical = [item for item in state.history if item["method"] == NUMERICAL_METHOD]
    if not numerical:
        return stage
    aliases = {stage.context.all_row_ids[key]: key for key in stage.context.observed}
    last_s = next((entry for entry in reversed(state.history) if entry["method"] != NUMERICAL_METHOD), None)
    prior_interpretation = None if last_s is None else {
        "source_round": last_s["round"], "text": memory["rounds"][str(last_s["round"])]["feedback_interpretation"],
    }
    provenance = {
        "schema": SWITCH_SCHEMA, "last_scientific_feedback_interpretation": prior_interpretation,
        "numerical_observation_batches": [
            {"source_round": item["round"], "policy": "Current-U Gradient-IVR",
             "observed_ids": [aliases[row["candidate_id"]] for row in item["records"]]}
            for item in numerical
        ],
        "interpretation": "Numerical batches give measured evidence. They carry no scientific proposal or "
                          "hypothesis assignment. Existing hypotheses retain their last scientific assessment.",
    }
    wire = json.loads(stage.messages[1]["content"])
    wire["acquisition_provenance"] = provenance
    messages = [stage.messages[0], {"role": "user", "content": dumps(wire)}]
    binding = {**stage.binding, "schema_version": SWITCH_SCHEMA, "wire_packet_sha256": digest(wire),
               "base_messages_sha256": digest(messages), "switch_provenance_sha256": digest(provenance)}
    return replace(stage, messages=messages, binding=binding, schema=SWITCH_SCHEMA)


def accept_scientific(stage, decision, final_ids):
    """Publish only the validated whole scientific batch and its original M2 updates."""
    final_ids = list(final_ids)
    if final_ids != decision.canonical_ids:
        raise ValueError("Scientific PureLLM must execute its complete validated B32 unchanged")
    return scientific.memory_after_final(stage, decision, final_ids)
