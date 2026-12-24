"""State-bound scientific proposals and final-acquisition M2 for the D pilot."""
from dataclasses import dataclass, replace
from pathlib import Path
import re

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3 import baseline_protocol as baseline
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.deterministic_validator import validate_plan
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.memory_manager import MemoryManager
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.response_schema import ResponseFormatError, parse_response
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.runner import stage_state

SCHEMA = "4g-scientific-b32-v1"
PROMPT = Path(__file__).with_name("SCIENTIFIC_PROMPT.txt")
MAIN_FIELDS = {"candidate_ids", "batch_reason", "notes", "feedback_interpretation",
               "hypothesis_updates", "batch_review"}
ROW_ID = re.compile(r"\b[CO]-[0-9]{1,12}\b")
BATCH_SIZE = 32


@dataclass(frozen=True)
class Decision:
    binding_sha256: str
    proposal: dict | None
    plan: dict | None
    comparisons: list
    canonical_ids: list
    errors: list
    assessment: baseline.Assessment | None = None

    @property
    def valid(self):
        return self.plan is not None and not self.errors

    def receipt(self):
        return {"binding_sha256": self.binding_sha256, "valid": self.valid,
                "proposal": self.proposal, "plan": self.plan, "comparisons": self.comparisons,
                "canonical_ids": self.canonical_ids, "errors": self.errors}


def stage_proposal(root, state, *, endpoint_scales, snapshot=None):
    """Stage the full observed/predicted partition, with only this trajectory's memory."""
    if len(state.history) != state.round or (state.round == 0) != (snapshot is None):
        raise ValueError("scientific memory requires exactly this trajectory's completed rounds")
    if snapshot is not None:
        rounds = snapshot["rounds"]
        if sorted(map(int, rounds)) != list(range(state.round)):
            raise ValueError("M2 memory rounds differ from the current trajectory length")
        for index, history in enumerate(state.history):
            remembered = rounds[str(index)]
            if (history["round"] != index
                    or remembered["checkpoint_sha256"] != history["checkpoint_sha256"]
                    or [record["sample_id"] for record in remembered["selected"]]
                    != [record["candidate_id"] for record in history["records"]]):
                raise ValueError("M2 memory does not match the ordered acquired-batch history")
    stage = stage_state(root, state, arm=baseline.ARM, endpoint_scales=endpoint_scales, snapshot=snapshot)
    prompt = PROMPT.read_text(encoding="utf-8").strip()
    messages = [{"role": "system", "content": prompt}, stage.messages[1]]
    binding = {**stage.binding, "arm": "Task-D-LLM-proposal", "prompt_version": SCHEMA,
               "schema_version": SCHEMA, "prompt_sha256": digest(prompt),
               "base_messages_sha256": digest(messages)}
    return replace(stage, binding=binding, messages=messages, schema=SCHEMA)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _validator(stage, plan):
    context = stage.context
    return validate_plan(plan, candidates=context.candidates, observed=context.observed,
                         all_row_ids=context.all_row_ids,
                         hypotheses=stage.memory.hypothesis_view(observed=context.observed,
                                                                 all_row_ids=context.all_row_ids))


def _decode_main(raw):
    if not isinstance(raw, dict) or set(raw) != MAIN_FIELDS:
        raise ResponseFormatError("expected the six scientific proposal fields")
    if not isinstance(raw["candidate_ids"], list) or len(raw["candidate_ids"]) > BATCH_SIZE:
        raise ResponseFormatError("expected at most 32 candidate IDs before repair")
    # Keep scope coordinates as received. The baseline decoder would otherwise
    # silently collapse an overlong answer whose only excess entries are duplicates.
    return {**baseline.decode_plan({key: value for key, value in raw.items() if key != "batch_review"}),
            "batch_review": raw["batch_review"]}


def _apply_patch(prior, scope, raw):
    if not isinstance(raw, dict):
        raise ResponseFormatError("expected one scoped scientific patch object")
    current = dict(prior.proposal)
    batch_review = current.pop("batch_review")
    fields = scope["plan_fields"]
    if ("batch_review" in raw) != ("batch_review" in fields):
        raise ResponseFormatError("batch_review patch must match the authorized scope")
    baseline_scope = {**scope, "plan_fields": [field for field in fields if field != "batch_review"]}
    patch = {key: value for key, value in raw.items() if key != "batch_review"}
    return {**baseline.apply_patch(current, baseline_scope, patch),
            "batch_review": raw.get("batch_review", batch_review)}


def assess_proposal(stage, reply, *, prior=None, scope=None):
    """Assess one raw reply, with scoped repair against the original state if supplied."""
    binding_sha256 = digest(stage.binding)
    if scope is not None and (prior is None or prior.binding_sha256 != binding_sha256
                              or scope != _repair_scope(stage, prior)):
        raise ValueError("repair scope is not bound to this proposal and state")
    try:
        raw = parse_response(reply) if isinstance(reply, str) else reply
        proposal = (_apply_patch(prior, scope, raw) if scope and scope["mode"] == "patch"
                    else _decode_main(raw))
    except ResponseFormatError as error:
        return Decision(binding_sha256, None, None, [], [],
                        [{"code": "format_error", "path": "", "detail": str(error)}])

    context = stage.context
    assessment = baseline.assess(proposal, candidates=context.candidates, observed=context.observed,
                                 validator=lambda plan: _validator(stage, plan))
    plan = {**assessment.plan, "batch_review": proposal["batch_review"]}
    errors = list(assessment.validation.errors)
    for slot, choice in enumerate(proposal["choices"]):
        if not choice["purpose"].strip() and "note_error" not in choice:
            errors.append({"code": "missing_marginal_purpose", "path": f"/choices/{slot}/purpose"})
    if not _text(proposal["batch_review"]):
        errors.append({"code": "missing_joint_review", "path": "/batch_review"})
    feedback = proposal["feedback_interpretation"]
    observed_refs = set(ROW_ID.findall(feedback))
    latest = {row["observed_id"] for row in stage.packet["memory"]["latest_feedback"]}
    if stage.context.round == 0:
        valid_feedback = feedback == "NO_PRIOR_BATCH"
    else:
        valid_feedback = (_text(feedback) and bool(latest & observed_refs)
                          and observed_refs <= context.observed.keys())
    if not valid_feedback:
        errors.append({"code": "missing_or_unbound_feedback", "path": "/feedback_interpretation"})
    assessment.validation.errors[:] = errors
    ids = [context.all_row_ids[choice["candidate_id"]] for choice in plan["choices"]
           if choice["candidate_id"] in context.candidates]
    return Decision(binding_sha256, proposal, plan, assessment.comparisons, ids, errors, assessment)


def _repair_scope(stage, decision):
    if decision.valid or decision.binding_sha256 != digest(stage.binding):
        raise ValueError("repair requires a rejected proposal bound to the current state")
    if decision.assessment is None:
        return {"mode": "full_replan", "errors": decision.errors}
    scope = baseline.repair_scope(decision.proposal, decision.assessment, stage.binding)
    if scope["mode"] == "patch":
        fields = {name for name in ("batch_review", "feedback_interpretation")
                  if any(error["path"] == f"/{name}" for error in decision.errors)}
        scope["plan_fields"] = sorted(set(scope["plan_fields"]) | fields)
        scope["repair_id"] = digest({"binding": stage.binding, "proposal": decision.proposal,
                                     "scope": {key: value for key, value in scope.items() if key != "repair_id"}})[:20]
    return scope


def repair_request(stage, decision):
    """Return a frozen repair scope and the corresponding full messages."""
    scope = _repair_scope(stage, decision)
    instruction, _ = baseline.repair_message(scope)
    if scope["mode"] == "patch":
        instruction = (instruction.replace('even when withdrawing them with "" and [].',
                                           'with a nonempty marginal purpose and an evidence array.')
                       + " When listed, use batch_review or feedback_interpretation as top-level fields."
                       + " A replacement row needs its own nonempty purpose.")
    return scope, [*stage.messages, {"role": "user", "content": instruction + "\n" + dumps(scope)}]


def memory_after_final(stage, decision, final_ids):
    """Persist hypotheses and the actual acquired B32, with model rationale provenance."""
    if not decision.valid or decision.binding_sha256 != digest(stage.binding):
        raise ValueError("the acquisition needs a validated proposal for this state")
    context = stage.context
    available = {context.all_row_ids[alias]: alias for alias in context.candidates}
    final_ids = list(final_ids)
    if len(final_ids) != BATCH_SIZE or len(set(final_ids)) != BATCH_SIZE or not set(final_ids) <= available.keys():
        raise ValueError("the final acquisition must contain 32 distinct current candidate IDs")
    plan = decision.plan
    if final_ids != decision.canonical_ids:
        original = {choice["candidate_id"]: choice for choice in plan["choices"]}
        choices = []
        for row in final_ids:
            alias = available[row]
            if alias in original:
                choices.append(original[alias])
            else:
                card = context.candidates[alias]
                choices.append({"candidate_id": alias, "molecule_id": card["molecule_id"],
                                "condition_anchor": {"PE/EA": card["conditions"]["PE/EA"]},
                                "reason": "Retained Current-U Gradient-IVR row.",
                                "references": [], "hypothesis_id": None})
        plan = {**plan, "choices": choices,
                "batch_strategy": "Final batch from the frozen IVR-constrained acquisition.",
                "batch_review": "The exact proposal, accepted substitutions and full-batch gains are in the selection receipt."}
    if not _validator(stage, plan).valid:
        raise ValueError("the final acquisition is inconsistent with the current scientific state")
    memory = MemoryManager.from_snapshot(stage.memory.snapshot(), seed=context.seed)
    memory.record_round(context.round, plan, observed=context.observed, all_row_ids=context.all_row_ids,
                        checkpoint_sha256=context.checkpoint, facts=context.facts, candidates=context.candidates)
    return memory.snapshot()
