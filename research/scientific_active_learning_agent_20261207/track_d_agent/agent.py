"""State-bound two-call scientific planner and batch decision."""

from copy import deepcopy
import re

from research.llm_numerical_overnight_20261205 import llm_protocol
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, file_digest, once, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.response_schema import parse_response

from .tools import BATCH_SIZE, MAX_TOOL_CALLS, POLICY, TOOL_BUDGET, TOOLS

PLAN_PROMPT = """Plan one B32 4g column-chromatography acquisition before any new label is acquired.
The target is joint V1/V2 normalized predictive accuracy after the standard QGeoGNN refit.
Use authorized measurements, current predictions and scientific theory as distinct sources.
Return one JSON object with bottleneck, competing_explanations (at least two strings),
scientific_question, information_gap, preliminary_design and tool_calls (possibly []).
Each call contains tool_name, arguments and purpose. Choose only diagnostics justified by the
question. The full current U is eligible and advertised. Do not choose the final batch yet."""
FINAL_ADDENDUM = """
Use the staged scientific plan and actual tool results when they are relevant. You can
disagree with any numerical recommendation. Add a top-level evidence_review list with one
object {receipt_id, disposition, reason} per supplied receipt. Disposition is trust, qualify
or decline. State the scientific reason, including why unreliable evidence does or does not
apply. When relying on a C comparator for single_factor, model_contrast, replicate or
model_repeat, acquire both rows in the batch. O comparators are already measured.
Record a rejection as a revise operation with status rejected and the existing immutable claim.
"""
PLAN_FIELDS = {
    "bottleneck", "competing_explanations", "scientific_question", "information_gap",
    "preliminary_design", "tool_calls",
}
MODEL_NAMES = {"gpt-6.2-astra", "gpt-6.2-astra@effort:xhigh"}
ROWS = re.compile(r"(?<![\w-])[CO]-[0-9]+(?![\w-])")
TOOL_IDS = re.compile(r"(?<![\w-])T-[a-f0-9]+(?![\w-])")
DEPENDENCIES = {"single_factor", "model_contrast", "replicate", "model_repeat"}


def _text(value):
    return type(value) is str and 0 < len(value.strip()) <= 1800


def _references(value, pattern):
    return set(pattern.findall(dumps(value)))


def _messages(system, packet):
    return [{"role": "system", "content": system}, {"role": "user", "content": dumps(packet, sort_keys=True)}]


def _bound_reply(directory, request, route):
    path = directory / "provider_reply.json"
    if not path.is_file():
        return None
    reply = read(path)
    if reply.get("job_id") != request["job_id"] or reply.get("request_sha256") != file_digest(directory / "request.json"):
        raise ValueError("provider reply is not bound to the frozen request")
    if reply.get("status") == "completed" and (
        reply.get("model") not in MODEL_NAMES or not reply.get("response_id") or
        any(reply.get(key) != value for key, value in route.items())
    ):
        raise ValueError("completed reply did not use the qualified model route")
    return reply


def _job(outbox, stage, tools, phase, messages, route, *, retry_suffix="", attempt=0):
    context = stage.context
    root = outbox / f"a1-adaptive-{context.seed}-r{context.round}-{phase}{retry_suffix}"
    packet = parse_response(messages[1]["content"])
    binding = {"seed": context.seed, "round": context.round, "phase": phase,
               "schema_version": POLICY, "source_state_sha256": tools.source,
               "fit_checkpoint_sha256": context.checkpoint,
               "scientific_source_sha256": digest(stage.binding),
               "scientific_wire_sha256": digest(packet["scientific_state"]),
               "prompt_sha256": digest(messages[0]["content"]),
               "wire_packet_sha256": digest(packet),
               "base_messages_sha256": digest(messages[:2])}
    if phase == "final":
        binding["plan_parent_job_id"] = packet["plan_ancestry"]["job_id"]
        binding["plan_parent_request_sha256"] = packet["plan_ancestry"]["request_sha256"]
        binding["validated_plan_sha256"] = digest(packet["scientific_plan"])
    request = {"job_id": root.name, "kind": "formal", "binding": binding, "messages": messages, "attempt": attempt}
    once(root / "request.json", request)
    return root, _bound_reply(root, request, route)


def _transport(outbox, stage, tools, phase, messages, route, *, repair=False):
    suffix = "-repair" if repair else ""
    root, reply = _job(outbox, stage, tools, phase, messages, route, retry_suffix=suffix, attempt=int(repair))
    if reply is None:
        return root, None, "WAITING_FOR_PROVIDER"
    if reply.get("status") == "completed":
        return root, reply, "REPLY"
    if not repair and reply.get("retry_safe") is True and not reply.get("response_id"):
        root, reply = _job(outbox, stage, tools, phase, messages, route, retry_suffix="-retry", attempt=1)
        if reply is None:
            return root, None, "WAITING_FOR_TRANSPORT_RETRY"
        if reply.get("status") == "completed":
            return root, reply, "REPLY"
    return root, None, "PROVIDER_STOP"


def _parse(raw):
    return parse_response(raw) if isinstance(raw, str) else raw


def assess_plan(raw, tools):
    plan = _parse(raw)
    if not isinstance(plan, dict) or plan.keys() != PLAN_FIELDS:
        raise ValueError("planning reply fields differ from the registered schema")
    explanations = plan["competing_explanations"]
    if (any(not _text(plan[key]) for key in PLAN_FIELDS - {"competing_explanations", "tool_calls"})
            or not isinstance(explanations, list) or not 2 <= len(explanations) <= 5
            or any(not _text(x) for x in explanations)):
        raise ValueError("planning requires a question, plausible alternatives and an explicit information gap")
    if not _references(plan, ROWS) <= tools.catalog.keys():
        raise ValueError("planning reply references a row outside current L/U")
    tools.validate_calls(plan["tool_calls"])
    return plan


def assess_final(raw, stage, tools, diagnostics):
    proposal = _parse(raw)
    if not isinstance(proposal, dict) or proposal.keys() != llm_protocol.MAIN_FIELDS | {"evidence_review"}:
        raise ValueError("batch reply fields differ from the registered schema")
    review = proposal["evidence_review"]
    if not isinstance(review, list) or any(
        not isinstance(item, dict) or set(item) != {"receipt_id", "disposition", "reason"}
        or not isinstance(item["receipt_id"], str) or item["disposition"] not in ("trust", "qualify", "decline")
        or not _text(item["reason"]) for item in review
    ):
        raise ValueError("each evidence review requires a receipt, a disposition and a reason")
    expected = {row["receipt_id"] for row in diagnostics}
    if (len(review) != len(expected) or {row["receipt_id"] for row in review} != expected
            or not _references(proposal, TOOL_IDS) <= expected):
        raise ValueError("evidence citations must use exactly the actual current-state tool receipts")
    if not _references(proposal, ROWS) <= tools.catalog.keys():
        raise ValueError("batch reply references a row outside current L/U")
    candidates = proposal["candidate_ids"]
    if not isinstance(candidates, list) or len(candidates) != BATCH_SIZE:
        raise ValueError("choice_count: select exactly 32 candidates")
    if any(not isinstance(row, str) or row not in tools.candidates for row in candidates):
        raise ValueError("each acquisition ID must belong to current U")
    if len(set(candidates)) != BATCH_SIZE:
        raise ValueError("duplicate acquisition ID")
    decision = llm_protocol.assess_proposal(stage, {k: v for k, v in proposal.items() if k != "evidence_review"})
    if not decision.valid:
        raise ValueError(dumps(decision.errors))
    selected = set(proposal["candidate_ids"])
    broken = [fact["reference_id"] for fact in decision.comparisons
              if fact["reference_kind"] == "candidate" and fact["requested_use"] in DEPENDENCIES
              and fact["reference_id"] not in selected]
    if broken:
        raise ValueError("proposed contrasts require their unmeasured peers in B32: " + ", ".join(sorted(set(broken))))
    unavailable = {row["receipt_id"] for row in diagnostics if row["evidence_kind"] == "unavailable"}
    for entry in review:
        if entry["receipt_id"] in unavailable and entry["disposition"] == "trust":
            raise ValueError("an unavailable diagnostic cannot be trusted")
    return decision, review


def _checked_reply(outbox, stage, tools, phase, messages, route, validator):
    directory, reply, status = _transport(outbox, stage, tools, phase, messages, route)
    if reply is None:
        return None, None, status
    try:
        value = validator(reply.get("text"))
    except ValueError as error:
        details = {"request_sha256": reply["request_sha256"], "error": str(error),
                   "original_response": reply.get("text")}
        once(directory / "validation_failure.json", details)
        repair = [*messages, {"role": "user", "content":
                  "Return one corrected full JSON answer. Preserve scientifically valid portions. "
                  "Apply only the corrections required by the host validation below.\n" + dumps(details, sort_keys=True)}]
        directory, reply, status = _transport(outbox, stage, tools, phase, repair, route, repair=True)
        if reply is None:
            return None, None, status
        try:
            value = validator(reply.get("text"))
        except ValueError as repaired_error:
            once(directory / "validation_failure.json", {
                "request_sha256": reply["request_sha256"], "error": str(repaired_error),
                "original_response": reply.get("text"),
            })
            return None, None, "VALIDATION_STOP"
    audit = {"job_id": directory.name, "response_id": reply["response_id"],
             "request_sha256": reply["request_sha256"], "model": reply["model"],
             "wire_mode": reply.get("wire_mode"), "key_slot": reply.get("key_slot"),
             "usage": reply.get("usage"), "budget_charge_units": reply.get("budget_charge_units")}
    return value, audit, "VALID"


def _diagnostics(directory, plan, tools):
    path = directory / "tool_receipts.json"
    binding = {"source_state_sha256": tools.source, "validated_plan_sha256": digest(plan)}
    if path.is_file():
        record = read(path)
        if record["binding"] != binding or digest(record["receipts"]) != record["receipts_sha256"]:
            raise ValueError("cached diagnostics do not belong to the validated plan and source state")
        return record["receipts"]
    results = [tools.execute("inspect_learning_state", {})]
    for call in plan["tool_calls"]:
        if call["tool_name"] == "inspect_learning_state":
            continue
        results.append(tools.execute(call["tool_name"], call["arguments"]))
    once(path, {"binding": binding, "receipts": results, "receipts_sha256": digest(results)})
    return results


def prepare_decision(directory, outbox, stage, tools, route, *, prior_decisions=()):
    """Stage or replay planner and final action. This function has no label access."""
    state = stage.context
    observation = {"policy": POLICY, "source_state_sha256": tools.source, "seed": state.seed,
                   "round": state.round, "checkpoint": state.checkpoint,
                   "ordered_candidate_aliases_sha256": digest(list(tools.candidates)),
                   "ordered_observed_aliases_sha256": digest(list(tools.observed)),
                   "candidate_exposure": "full_current_U_on_both_primary_calls",
                   "candidate_count": len(tools.candidates), "label_budget": 32,
                   "tool_call_cap": MAX_TOOL_CALLS, "tool_budget_units": TOOL_BUDGET,
                   "primary_llm_call_count": 2}
    once(directory / "agent_state.json", observation)
    wire = parse_response(stage.messages[1]["content"])
    if digest(wire) != stage.binding["wire_packet_sha256"]:
        raise ValueError("scientific wire differs from the checkpoint-bound catalog")
    base = {"scientific_state": wire, "decision_memory": list(prior_decisions)[-3:]}
    catalog = [{"tool_name": name, "cost_units": cost, "arguments": args, "purpose": purpose}
               for name, (cost, args, purpose) in TOOLS.items()]
    messages = _messages(PLAN_PROMPT, {**base, "learning_state": tools.state,
                         "available_tools": catalog, "tool_qualifications": tools.qualifications,
                         "tool_call_cap": MAX_TOOL_CALLS, "tool_budget_units": TOOL_BUDGET})
    plan, plan_audit, status = _checked_reply(outbox, stage, tools, "plan", messages, route,
                                            lambda raw: assess_plan(raw, tools))
    if plan is None:
        return None, None, status
    once(directory / "scientific_plan.json", {"plan": plan, "provider": plan_audit})
    diagnostics = _diagnostics(directory, plan, tools)
    ancestry = {key: plan_audit[key] for key in ("job_id", "request_sha256")}
    packet = {**base, "scientific_plan": plan, "plan_ancestry": ancestry, "tool_receipts": diagnostics}
    messages = _messages(stage.messages[0]["content"] + FINAL_ADDENDUM, packet)
    final, final_audit, status = _checked_reply(outbox, stage, tools, "final", messages, route,
                                                lambda raw: assess_final(raw, stage, tools, diagnostics))
    if final is None:
        return None, None, status
    decision, evidence = final
    audit = {**decision.receipt(), "policy": POLICY, "source_state_sha256": tools.source,
             "plan_provider": plan_audit, "final_provider": final_audit,
             "plan_sha256": digest(plan), "tool_receipts_sha256": digest(diagnostics),
             "tool_units": sum(tool["compute_cost"]["tool_units"] for tool in diagnostics),
             "evidence_review": deepcopy(evidence)}
    once(directory / "validated_agent_decision.json", audit)
    return decision, audit, "BATCH_VALIDATED"
