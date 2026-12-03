"""Opt-in PureLLM reply, deterministic evidence checks, and bounded repair."""
from dataclasses import dataclass
from decimal import Decimal
import re

from .metadata_view import CONDITION_AXES, condition_changes
from .records import digest
from .response_schema import ResponseFormatError

ARM = "A7-baseline"
SCHEMA = "pure-llm-a7-baseline-plan-1"
TARGET_COUNT = 32
_MODEL_AXES = ("PE/EA", "loading_solvent", "loading_solvent_volume")
_EVIDENCE_USES = ("observed", "prediction", "analogy", "replicate", "single_factor",
                  "model_repeat", "model_contrast")
_NOTE_FIELDS = {"candidate_id", "purpose", "evidence", "hypothesis_id"}
_PLAN_FIELDS = {"candidate_ids", "batch_reason", "notes", "feedback_interpretation",
                "hypothesis_updates"}
_PATCH_FIELDS = {"repair_id", "slots", "append", "batch_reason", "feedback_interpretation",
                 "hypothesis_updates"}
_ROW_ID = re.compile(r"[CO]-[0-9]{4,12}\Z")
_SCIENTIFIC_ERRORS = {"unknown_evidence", "unsupported_evidence_use", "self_evidence",
                      "unbound_reason_identity", "unknown_hypothesis_reference"}
_ID_ERRORS = {"already_observed", "not_in_current_pool", "unknown_candidate_id",
              "invalid_candidate_id", "duplicate_candidate_id"}
_NO_PURPOSE = "No per-candidate purpose supplied."
_PATCH_PROMPT = """Return one JSON patch for the supplied repair_id. Supply exactly the listed
zero-based slots in slots. Each entry has slot and may set candidate_id, purpose,
evidence and hypothesis_id. Only replace_candidate_slots may choose a different
candidate, from the full eligible pool. In reconsider_slots explicitly supply
purpose and evidence, even when withdrawing them with "" and []. Reassess whether
the original candidate still helps the prediction goal. Unspecified fields remain
as they were when the candidate stays. A new candidate starts without the old
purpose, hypothesis or evidence. Supply append only for the requested missing
choices, using the same fields without slot. Return the listed plan_fields and
nothing else. Review the batch_reason when it is listed. Do not reorder or edit
any other choice."""
_REPLAN_PROMPT = """The previous response cannot be repaired locally. Use the same complete
state and return a new plan in the main response format. Select the entire batch."""


def _text(value, limit):
    return isinstance(value, str) and len(value) <= limit


def _note(note):
    if not isinstance(note, dict) or note.keys() - _NOTE_FIELDS:
        raise ResponseFormatError("unknown choice note field")
    evidence = note.get("evidence", [])
    purpose = note.get("purpose", "")
    hypothesis_id = note.get("hypothesis_id")
    candidate_id = note.get("candidate_id")
    if (not _text(purpose, 1200) or not isinstance(evidence, list)
            or candidate_id is not None and not _text(candidate_id, 32)
            or hypothesis_id is not None and not _text(hypothesis_id, 50)):
        raise ResponseFormatError("invalid choice note")
    unique = []
    seen = set()
    for ref in evidence:
        if (not isinstance(ref, dict) or not {"id", "use"} <= ref.keys()
                or ref.keys() - {"id", "use", "axis"}
                or not _text(ref["id"], 32) or ref["use"] not in _EVIDENCE_USES
                or "axis" in ref and (ref["use"] not in ("single_factor", "model_contrast")
                                      or not _text(ref["axis"], 40))):
            raise ResponseFormatError("invalid evidence entry")
        signature = (ref["id"], ref["use"], ref.get("axis"))
        if signature not in seen:
            unique.append(ref)
            seen.add(signature)
    return {"candidate_id": candidate_id, "purpose": purpose,
            "evidence": unique, "hypothesis_id": hypothesis_id}


def decode_plan(reply):
    """Normalize an answer without making a choice on the model's behalf."""
    if (not isinstance(reply, dict) or reply.keys() - _PLAN_FIELDS
            or "candidate_ids" not in reply):
        raise ResponseFormatError("expected a candidate_ids array")
    ids, notes = reply["candidate_ids"], reply.get("notes", [])
    if not isinstance(ids, list) or not isinstance(notes, list):
        raise ResponseFormatError("candidate_ids and notes must be arrays")
    known = {identity for identity in ids if isinstance(identity, str)}
    by_id = {}
    for raw in notes:
        identity = raw.get("candidate_id") if isinstance(raw, dict) else None
        if not isinstance(identity, str) or identity not in known or identity in by_id:
            raise ResponseFormatError("notes must name distinct proposed candidate IDs")
        try:
            note = _note(raw)
        except ResponseFormatError as error:
            note = {**_note({"candidate_id": identity}), "note_error": str(error), "original_note": raw}
        by_id[identity] = note
    # An overlong answer made overlong solely by identical duplicate IDs can be
    # reduced without choosing or dropping any distinct experiment.
    if len(ids) > TARGET_COUNT and len(known) == TARGET_COUNT and all(isinstance(x, str) for x in ids):
        ids = list(dict.fromkeys(ids))
    batch_reason = reply.get("batch_reason")
    values = {"batch_reason": batch_reason if _text(batch_reason, 2000) else "",
              "feedback_interpretation": reply.get("feedback_interpretation", ""),
              "hypothesis_updates": reply.get("hypothesis_updates", [])}
    _check_plan_fields(values)
    choices = []
    for identity in ids:
        identity = identity if _text(identity, 32) else None
        choices.append(by_id[identity] if identity in by_id else _note({"candidate_id": identity}))
    return {**values, "choices": choices}


def _check_plan_fields(values):
    if (not _text(values["batch_reason"], 2000)
            or not _text(values["feedback_interpretation"], 2000)
            or not isinstance(values["hypothesis_updates"], list)):
        raise ResponseFormatError("invalid batch reason, feedback or hypothesis updates")


def compare_evidence(candidate, reference, *, observed):
    """Compare exact recorded conditions and the predictor's chemical input signature."""
    left, right = candidate["conditions"], reference["conditions"]
    missing = [axis for axis in CONDITION_AXES if left.get(axis) in (None, "") or right.get(axis) in (None, "")]
    changes = list(condition_changes(left, right, axes=tuple(axis for axis in CONDITION_AXES if axis not in missing)))
    model_missing = [axis for axis in _MODEL_AXES if axis in missing]
    model_changes = [axis for axis in _MODEL_AXES if axis in changes]
    if any(axis in missing for axis in ("density", "sample_volume")):
        model_missing.append("loading_amount_mg")
    else:
        left_amount = Decimal(str(left["density"])) * Decimal(str(left["sample_volume"]))
        right_amount = Decimal(str(right["density"])) * Decimal(str(right["sample_volume"]))
        if left_amount != right_amount:
            model_changes.append("loading_amount_mg")
    same = candidate["molecule_id"] == reference["molecule_id"]
    return {
        "candidate_id": candidate["id"], "reference_id": reference["id"],
        "reference_kind": "observed" if observed else "candidate",
        "candidate_molecule_id": candidate["molecule_id"], "reference_molecule_id": reference["molecule_id"],
        "same_molecule": same, "changed_recorded_axes": changes, "missing_recorded_axes": missing,
        "changed_recorded_values": {axis: [left[axis], right[axis]] for axis in changes},
        "changed_model_axes": model_changes, "missing_model_axes": model_missing,
        "same_model_inputs": False if not same or model_changes else (None if model_missing else True),
    }


def _evidence_relationship(ref, fact):
    use, expected = ref["use"], ref.get("axis")
    observed = fact["reference_kind"] == "observed"
    same = fact["same_molecule"]
    changes, missing = fact["changed_recorded_axes"], fact["missing_recorded_axes"]
    fallback = "observed_evidence" if observed else "prediction_comparison"
    if use == "observed":
        return fallback if observed else None
    if use == "prediction":
        return fallback if not observed else None
    if use == "analogy":
        return "cross_molecule_analogy" if not same else None
    if use == "replicate":
        return "replicate" if same and not changes and not missing else None
    if use == "single_factor":
        return "single_factor_contrast" if (same and not missing and len(changes) == 1
                                           and expected in (None, changes[0])) else None
    if use == "model_repeat":
        return fallback if fact["same_model_inputs"] is True else None
    model_changes = fact["changed_model_axes"]
    if same and not fact["missing_model_axes"] and len(model_changes) == 1 and expected in (None, model_changes[0]):
        return "condition_response" if changes else fallback
    return None


@dataclass
class Assessment:
    plan: dict
    validation: object
    comparisons: list


def assess(proposal, *, candidates, observed, validator):
    """Compile a proposal to the existing fit/memory plan without adding evidence."""
    errors, facts, choices = [], [], []
    lab = {**candidates, **observed}
    for slot, note in enumerate(proposal["choices"]):
        identity = note["candidate_id"]
        candidate = candidates.get(identity)
        references, seen = [], set()
        if "note_error" in note:
            errors.append({"code": "invalid_note_format", "path": f"/choices/{slot}", "detail": note["note_error"]})
        for i, ref in enumerate(note["evidence"]):
            rid = ref["id"]
            code = None
            if rid in seen:
                code = "duplicate_evidence_reference"
            elif identity == rid:
                code = "self_evidence"
            elif rid not in lab:
                code = "unknown_evidence"
            elif candidate is not None:
                fact = compare_evidence(candidate, lab[rid], observed=rid in observed)
                relation = _evidence_relationship(ref, fact)
                facts.append({"slot": slot, "requested_use": ref["use"], "supported": relation is not None, **fact})
                if relation is None:
                    code = "unsupported_evidence_use"
                else:
                    reference = {key: fact[key] for key in ("reference_id", "reference_kind")}
                    reference["relationship"] = relation
                    if relation == "single_factor_contrast":
                        reference["changed_axis"] = fact["changed_recorded_axes"][0]
                    references.append(reference)
            if code:
                issue = {"code": code, "path": f"/choices/{slot}/references/{i}", "use": ref["use"]}
                if _ROW_ID.fullmatch(rid):
                    issue["reference_id"] = rid
                errors.append(issue)
            seen.add(rid)
        choices.append({"candidate_id": identity, "molecule_id": candidate["molecule_id"] if candidate else "",
                        "condition_anchor": {"PE/EA": candidate["conditions"]["PE/EA"]} if candidate else {},
                        "reason": note["purpose"].strip() or _NO_PURPOSE, "references": references,
                        "hypothesis_id": note["hypothesis_id"]})
    plan = {"choices": choices, "batch_strategy": proposal["batch_reason"],
            "batch_review": "Candidate membership and stated structured comparisons checked by the host.",
            "feedback_interpretation": proposal["feedback_interpretation"],
            "hypothesis_updates": proposal["hypothesis_updates"]}
    validation = validator(plan)
    validation.errors.extend(errors)
    invalid = {int(e["path"].split("/")[2]) for e in errors}
    validation.legal_choice_indices = [i for i in validation.legal_choice_indices if i not in invalid]
    return Assessment(plan, validation, facts)


def repair_scope(proposal, assessment, binding):
    """Allow replacing only invalid identities and slots with an invalid scientific basis."""
    slots, reconsider, replace, updates, fields = set(), set(), set(), set(), set()
    errors = assessment.validation.errors
    if len(proposal["choices"]) > TARGET_COUNT:
        return {"mode": "full_replan", "reason": "too_many_candidate_ids"}
    for issue in errors:
        path = issue["path"].split("/")
        code = issue["code"]
        if path[1] == "choices" and len(path) > 2:
            slot = int(path[2])
            slots.add(slot)
            if code in _ID_ERRORS:
                replace.add(slot)
            if code in _SCIENTIFIC_ERRORS:
                reconsider.add(slot)
        elif path[1] == "hypothesis_updates" and len(path) > 2:
            updates.add(int(path[2]))
        elif path[1] == "batch_strategy":
            fields.add("batch_reason")
    append = TARGET_COUNT - len(proposal["choices"])
    if reconsider or replace or append:
        fields.add("batch_reason")
    if updates:
        fields.add("hypothesis_updates")
    result = {
        "mode": "patch", "slots": sorted(slots), "reconsider_slots": sorted(reconsider),
        "replace_candidate_slots": sorted(replace | reconsider), "append_count": append,
        "plan_fields": sorted(fields), "hypothesis_update_slots": sorted(updates),
        "current_slots": [{"slot": i, **proposal["choices"][i]} for i in sorted(slots)],
        "current_batch_reason": proposal["batch_reason"], "errors": errors,
        "comparison_facts": [fact for fact in assessment.comparisons if fact["slot"] in slots],
        "candidate_ids": [choice["candidate_id"] for choice in proposal["choices"]],
    }
    result["repair_id"] = digest({"binding": binding, "proposal": proposal, "scope": result})[:20]
    return result


def repair_message(scope):
    instruction = _PATCH_PROMPT if scope["mode"] == "patch" else _REPLAN_PROMPT
    return instruction, scope


def apply_patch(proposal, scope, reply):
    if (not isinstance(reply, dict) or reply.keys() - _PATCH_FIELDS
            or reply.get("repair_id") != scope["repair_id"]):
        raise ResponseFormatError("patch does not match this repair request")
    fields = set(scope["plan_fields"])
    if reply.keys() - {"repair_id", "slots", "append"} != fields:
        raise ResponseFormatError("patch changes fields outside its scope or omits a requested field")
    edits, append = reply.get("slots", []), reply.get("append", [])
    if not isinstance(edits, list) or not isinstance(append, list) or len(append) != scope["append_count"]:
        raise ResponseFormatError("patch has invalid slots or append count")
    if any(not isinstance(edit, dict) or type(edit.get("slot")) is not int for edit in edits):
        raise ResponseFormatError("patch has an invalid slot")
    if sorted(edit["slot"] for edit in edits) != scope["slots"]:
        raise ResponseFormatError("patch must edit exactly the permitted slots")
    result = {**proposal, **{key: reply[key] for key in fields}, "choices": list(proposal["choices"])}
    _check_plan_fields(result)
    if "hypothesis_updates" in fields:
        old, new = proposal["hypothesis_updates"], result["hypothesis_updates"]
        allowed = scope["hypothesis_update_slots"]
        if len(old) != len(new) or any(a != b and i not in allowed for i, (a, b) in enumerate(zip(old, new))):
            raise ResponseFormatError("patch changes a locked hypothesis update")
    for edit in edits:
        slot = edit["slot"]
        changes = {key: value for key, value in edit.items() if key != "slot"}
        prior = proposal["choices"][slot]
        new_identity = changes.get("candidate_id", prior["candidate_id"])
        changed = new_identity != prior["candidate_id"]
        if changed and slot not in scope["replace_candidate_slots"]:
            raise ResponseFormatError("candidate is locked")
        if slot in scope["reconsider_slots"] and not {"purpose", "evidence"} <= changes.keys():
            raise ResponseFormatError("reconsidered choices must explicitly state or withdraw purpose and evidence")
        if "note_error" in prior and not changes.keys() & {"purpose", "evidence", "hypothesis_id"}:
            raise ResponseFormatError("malformed notes must be explicitly repaired or withdrawn")
        base = {"candidate_id": new_identity} if changed else {key: prior[key] for key in _NOTE_FIELDS}
        result["choices"][slot] = _note({**base, **changes})
    if any(not isinstance(choice, dict) or "candidate_id" not in choice for choice in append):
        raise ResponseFormatError("missing appended candidate ID")
    result["choices"].extend(_note(choice) for choice in append)
    return result
