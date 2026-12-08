"""Two-call scientific protocol with the same A7 catalog and B32 validator as P0."""

from dataclasses import replace
import json
from pathlib import Path

from research.llm_numerical_overnight_20261205 import llm_protocol as p0
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps


PROMPT = Path(__file__).with_name("PURELLM_VNEXT_PROMPT.md")
VERSION = "4g-scientific-vnext-v1"
PLAN_FIELDS = {
    "bottleneck", "feedback_review", "observed_evidence_ids", "competing_explanations",
    "allocation", "stop_or_defer",
}


def system_prompt(phase):
    sections = PROMPT.read_text(encoding="utf-8").split("\n## ")
    planning, submission = (section.partition("\n")[2].strip() for section in sections[1:])
    instruction = {"plan": planning, "submit": submission}[phase]
    return p0.PROMPT.read_text(encoding="utf-8").strip() + "\n\n" + instruction


def planning_stage(stage, *, method="P1", quantitative_state=None):
    if method not in {"P1", "H1"} or (method == "P1") != (quantitative_state is None):
        raise ValueError("P1 has the original scientific packet, H1 adds one quantitative state")
    user = stage.messages[1]
    if quantitative_state is not None:
        wire = json.loads(user["content"])
        if "quantitative_learning_state" in wire or not isinstance(quantitative_state, dict):
            raise ValueError("invalid quantitative learning state extension")
        user = {**user, "content": dumps({**wire, "quantitative_learning_state": quantitative_state})}
    system = system_prompt("plan")
    messages = [{"role": "system", "content": system}, user]
    binding = {
        **stage.binding,
        "arm": method,
        "original_binding_sha256": digest(stage.binding),
        "prompt_version": VERSION,
        "schema_version": f"{VERSION}-plan",
        "prompt_sha256": digest(system),
        "base_messages_sha256": digest(messages),
        "original_wire_packet_sha256": stage.binding["wire_packet_sha256"],
        "wire_packet_sha256": digest(json.loads(user["content"])),
        "quantitative_state_sha256": digest(quantitative_state) if quantitative_state is not None else None,
    }
    return replace(stage, binding=binding, messages=messages, schema=binding["schema_version"])


def _short_text(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 2_000


def assess_plan(stage, reply):
    """Validate planning structure, evidence visibility and the proposed slot budget."""
    value = p0.parse_response(reply) if isinstance(reply, str) else reply
    if not isinstance(value, dict) or value.keys() != PLAN_FIELDS:
        raise ValueError("return exactly the six declared planning fields")
    for field in ("bottleneck", "feedback_review", "stop_or_defer"):
        if not _short_text(value[field]):
            raise ValueError(f"{field} needs a nonempty concise string")
    explanations = value["competing_explanations"]
    if not isinstance(explanations, list) or not 1 <= len(explanations) <= 3 or not all(map(_short_text, explanations)):
        raise ValueError("provide one to three concise competing explanations")
    allocation = value["allocation"]
    if not isinstance(allocation, list) or not 1 <= len(allocation) <= 8:
        raise ValueError("allocate the batch over one to eight purpose groups")
    for group in allocation:
        if (not isinstance(group, dict) or group.keys() != {"purpose", "slots"}
                or not _short_text(group["purpose"]) or type(group["slots"]) is not int or group["slots"] < 1):
            raise ValueError("every allocation group needs a purpose and positive integer slots")
    if sum(group["slots"] for group in allocation) != p0.BATCH_SIZE:
        raise ValueError("allocation slots must total 32")
    evidence = value["observed_evidence_ids"]
    if (not isinstance(evidence, list) or not all(isinstance(row, str) for row in evidence)
            or len(evidence) != len(set(evidence)) or not set(evidence) <= stage.context.observed.keys()):
        raise ValueError("observed evidence must use unique visible O IDs")
    latest = {row["observed_id"] for row in stage.packet["memory"]["latest_feedback"]}
    if stage.context.round == 0:
        if value["feedback_review"] != "NO_PRIOR_BATCH":
            raise ValueError("use NO_PRIOR_BATCH at L333")
    elif not latest.intersection(evidence):
        raise ValueError("cite at least one latest-batch O ID")
    return value


def submission_stage(stage, plan, *, planning_reply_sha256):
    plan = assess_plan(stage, plan)
    system = system_prompt("submit")
    review = {"role": "user", "content": dumps({"validated_draft_plan": plan})}
    messages = [{"role": "system", "content": system}, stage.messages[1], review]
    binding = {
        **stage.binding,
        "schema_version": f"{VERSION}-submit",
        "prompt_sha256": digest(system),
        "base_messages_sha256": digest(messages),
        "planning_binding_sha256": digest(stage.binding),
        "planning_reply_sha256": planning_reply_sha256,
        "plan_sha256": digest(plan),
    }
    return replace(stage, binding=binding, messages=messages, schema=binding["schema_version"])
