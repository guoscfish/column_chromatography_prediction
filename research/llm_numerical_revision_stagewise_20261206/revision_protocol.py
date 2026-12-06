"""Matched E/F messages and bound validation of LLM-authored revisions."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

from research.llm_numerical_overnight_20261205 import llm_protocol as llm
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.response_schema import ResponseFormatError, parse_response

from .revision import BATCH_SIZE, CONTRAST_USES, SWAP_CAP, apply_changes, dependency_status


PROMPT = Path(__file__).with_name("REVISION_PROMPT.md")
SCHEMA = "4g-llm-revision-b32-v1"
JOB_ID = re.compile(r"b-formal-([EF])-(157|887|2357|6101|12203)-r0(-repair)?\Z")
REPLY_FIELDS = {"changes", "batch_reason", "batch_review"}
CHANGE_FIELDS = {"outgoing_id", "incoming_id", "replacement_reason", "evidence", "required_peers"}
MOLECULE_ID = re.compile(r"\bM-\d{3,4}\b")
CANONICAL_ID = re.compile(r"\b[a-f0-9]{20}\b")


@dataclass(frozen=True)
class RevisionStage:
    arm: str
    source: object
    original_receipt: dict
    original: tuple
    dependencies: dict
    positions: dict
    visible_candidates: frozenset
    visible_molecules: frozenset
    binding: dict
    messages: list


class RevisionError(ValueError):
    """A reply that failed deterministic format, eligibility or evidence checks."""

    def __init__(self, message, locked=None):
        super().__init__(message)
        self.locked = locked


def _compact_diagnostics(diagnostics, aliases):
    entries = []
    for row in diagnostics["points"]:
        nearest = row["most_redundant_original"]
        entries.append([aliases[row["position"]], row["original"], row["conditional_gain"],
                        row["singleton_gain"], aliases[nearest[0]["position"]], nearest[0]["cosine"]])
    valid = [row for row in diagnostics["swaps"] if not row["missing_dependencies"]]
    by_gain = sorted(valid, key=lambda row: (-row["gain_delta"], aliases[row["outgoing"]], aliases[row["incoming"]]))
    return {
        "criterion": "Current-U two-output posterior integrated variance reduction; proxy only",
        "initial_posterior_risk": diagnostics["initial_risk"],
        "original_full_batch_gain": diagnostics["original_gain"],
        "point_columns": ["C_id", "in_original_B32", "conditional_gain", "singleton_gain",
                          "most_redundant_other_original_C", "gradient_information_cosine"],
        "conditional_gain_definition": (
            "For selected rows: G(B32)-G(B31 without row). For alternatives: G(B33 with row)-G(B32)."
        ),
        "points": sorted(entries),
        "swap_columns": ["outgoing_C", "incoming_C", "complete_B32_gain_after", "gain_delta_vs_original"],
        "top_12_legal_single_swaps": [[aliases[row["outgoing"]], aliases[row["incoming"]],
                                      row["gain_after"], row["gain_delta"]] for row in by_gain[:12]],
    }


def _project_packet(stage, eligible, receipt):
    packet = json.loads(stage.messages[1]["content"])
    if (digest(packet) != stage.binding["wire_packet_sha256"] or packet["round"] != 0
            or packet["wire_schema"] != "a7_baseline_grouped_v1"):
        raise ValueError("original displayed A7 packet does not bind the accepted common state")
    scientific_text = dumps({"proposal": receipt["proposal"], "comparisons": receipt["comparisons"]})
    referenced = set(llm.ROW_ID.findall(scientific_text)) & stage.context.candidates.keys()
    included = eligible | referenced
    aliases_seen = set()
    groups = {}
    position = packet["table_columns"]["candidates"].index("id")
    kept_molecules = set(MOLECULE_ID.findall(scientific_text))
    for key, group in packet["molecules"].items():
        rows = [row for row in group["candidates"] if row[position] in included]
        aliases_seen.update(row[position] for row in rows)
        if rows or group["observed"] or key in kept_molecules:
            groups[key] = {**group, "candidates": rows}
    if aliases_seen != included:
        raise ValueError("revision candidates differ from the original wire packet")
    return {**packet, "molecules": groups, "candidate_count": len(included)}, included - eligible


def stage_revision(arm, stage, original_receipt, original, ivr, dependencies, pool_ids, diagnostics=None):
    """Build E/F from the same source receipt and candidate/observation snapshot."""
    if arm not in {"E", "F"} or (arm == "F") != (diagnostics is not None):
        raise ValueError("only arm F receives numerical diagnostics")
    if (not original_receipt.get("valid") or original_receipt.get("errors")
            or original_receipt.get("binding_sha256") != digest(stage.binding)):
        raise ValueError("the original proposal is not accepted for this exact common state")
    original, ivr = tuple(map(int, original)), tuple(map(int, ivr))
    by_canonical = {stage.context.all_row_ids[alias]: alias for alias in stage.context.candidates}
    if (len(original) != BATCH_SIZE or len(set(original)) != BATCH_SIZE or len(set(ivr)) != BATCH_SIZE
            or len(ivr) != BATCH_SIZE or len(pool_ids) != len(by_canonical) or set(pool_ids) != by_canonical.keys()
            or any(not 0 <= position < len(pool_ids) for position in set(original) | set(ivr))
            or original_receipt["canonical_ids"] != [pool_ids[position] for position in original]):
        raise ValueError("revision needs the original ordered B32 and the same ordered U mapping")
    aliases = {position: by_canonical[pool_ids[position]] for position in set(original) | set(ivr)}
    positions = {alias: position for position, alias in aliases.items()}
    packet, context_only = _project_packet(stage, set(positions), original_receipt)
    notes = original_receipt["proposal"]["choices"]
    if [note["candidate_id"] for note in notes] != [aliases[row] for row in original]:
        raise ValueError("accepted scientific notes are out of order")
    common = {
        "a7_tables": packet, "eligible_revision_candidate_ids": sorted(positions),
        "context_only_candidate_ids": sorted(context_only),
        "original_scientific_batch_in_slot_order": notes,
        "original_batch_reason": original_receipt["proposal"]["batch_reason"],
        "original_joint_review": original_receipt["proposal"]["batch_review"],
        "protected_dependencies": [{"C_id": aliases[row], "requires": [aliases[peer] for peer in peers]}
                                   for row, peers in sorted(dependencies.items())],
        "maximum_modified_original_slots": SWAP_CAP,
    }
    prompt = PROMPT.read_text(encoding="utf-8").strip()
    payload = {**common, **({"numerical_diagnostics": _compact_diagnostics(diagnostics, aliases)}
                          if diagnostics is not None else {})}
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": dumps(payload)}]
    binding = {**stage.binding, "arm": arm, "schema_version": SCHEMA, "prompt_version": SCHEMA,
               "prompt_sha256": digest(prompt), "base_messages_sha256": digest(messages),
               "wire_packet_sha256": digest(payload), "common_revision_input_sha256": digest(common),
               "original_binding_sha256": digest(stage.binding),
               "original_proposal_receipt_sha256": digest(original_receipt)}
    return RevisionStage(arm, stage, original_receipt, original, dependencies, positions,
                         frozenset(positions) | context_only, frozenset(packet["molecules"]), binding, messages)


def _pair(change):
    if not isinstance(change, dict) or change.keys() != CHANGE_FIELDS:
        raise RevisionError("each change must supply exactly the named change fields")
    out_id, in_id = change["outgoing_id"], change["incoming_id"]
    if not isinstance(out_id, str) or not isinstance(in_id, str):
        raise RevisionError("outgoing_id and incoming_id must be C ID strings")
    return out_id, in_id


def _visible(text, stage):
    return (set(llm.ROW_ID.findall(text)) <= stage.visible_candidates | stage.source.context.observed.keys()
            and set(MOLECULE_ID.findall(text)) <= stage.visible_molecules
            and not CANONICAL_ID.search(text))


def validate_revision(staged, reply_text, evaluator, *, prior_error=None):
    """Use the original science validator and recompute the exact accepted B32."""
    if not isinstance(reply_text, str):
        raise RevisionError("expected a textual JSON revision")
    try:
        raw = parse_response(reply_text)
    except ResponseFormatError as error:
        raise RevisionError(str(error)) from None
    if not isinstance(raw, dict) or raw.keys() != REPLY_FIELDS or not isinstance(raw["changes"], list):
        raise RevisionError("expected one object with changes, batch_reason and batch_review")
    changes = raw["changes"]
    ids = tuple(_pair(change) for change in changes)
    if prior_error and prior_error.locked is not None and sorted(ids) != sorted(prior_error.locked):
        raise RevisionError("repair changed a locked outgoing/incoming decision", prior_error.locked)
    if set(staged.positions.values()) != evaluator.positions.keys():
        raise ValueError("revision evaluator does not cover the same candidate union")
    if any(out_id not in staged.positions or in_id not in staged.positions for out_id, in_id in ids):
        raise RevisionError("both change IDs must be in eligible_revision_candidate_ids")
    positions = [(staged.positions[out_id], staged.positions[in_id]) for out_id, in_id in ids]
    try:
        batch = apply_changes(staged.original, positions, evaluator.positions, staged.dependencies)
    except ValueError as error:
        raise RevisionError(str(error)) from None
    aliases = {position: alias for alias, position in staged.positions.items()}
    final_aliases = [aliases[position] for position in batch]
    selected = set(final_aliases)
    examples = {note["candidate_id"]: note for note in staged.original_receipt["proposal"]["choices"]}
    for name in ("batch_reason", "batch_review"):
        value = raw[name]
        if not isinstance(value, str) or not value.strip() or not _visible(value, staged):
            raise RevisionError(f"{name} must be nonempty and use only visible row and molecule IDs", ids)
    for change, (_, incoming) in zip(changes, ids, strict=True):
        reason, refs, peers = (change[name] for name in ("replacement_reason", "evidence", "required_peers"))
        if not isinstance(reason, str) or not reason.strip() or not _visible(reason, staged):
            raise RevisionError(f"{incoming}: replacement_reason must be nonempty and use visible IDs", ids)
        if (not isinstance(refs, list) or any(not isinstance(ref, dict) or not isinstance(ref.get("id"), str)
                                             or not _visible(ref["id"], staged) for ref in refs)):
            raise RevisionError(f"{incoming}: malformed evidence or evidence with a hidden ID", ids)
        if (not isinstance(peers, list) or any(not isinstance(peer, str) for peer in peers)
                or len(set(peers)) != len(peers) or incoming in peers or not set(peers) <= selected):
            raise RevisionError(f"{incoming}: required_peers must be unique other final candidate IDs", ids)
        cited = {ref["id"] for ref in refs if isinstance(ref.get("use"), str) and ref["use"] in CONTRAST_USES}
        if not set(peers) <= cited:
            raise RevisionError(f"{incoming}: every required peer needs structured contrast or repeat evidence", ids)
        examples[incoming] = {"candidate_id": incoming, "purpose": reason, "evidence": refs, "hypothesis_id": None}
    original_proposal = staged.original_receipt["proposal"]
    plan = llm.assess_proposal(staged.source, {
        "candidate_ids": final_aliases, "notes": [examples[alias] for alias in final_aliases],
        "feedback_interpretation": original_proposal["feedback_interpretation"],
        "hypothesis_updates": original_proposal["hypothesis_updates"],
        "batch_reason": raw["batch_reason"], "batch_review": raw["batch_review"],
    })
    if not plan.valid:
        raise RevisionError("scientific validation errors: " + dumps(plan.errors), ids)
    # This full recalculation is for reporting. It never determines acceptance.
    return {"batch": list(batch), "canonical_ids": plan.canonical_ids,
            "gain_before": evaluator(staged.original), "gain_after": evaluator(batch),
            "changes": [{**change, "slot": staged.original.index(outgoing)}
                        for change, (outgoing, _) in zip(changes, positions, strict=True)],
            "actual_swaps": len(changes), "no_swap": not changes,
            "original_overlap_fraction": 1 - len(changes) / BATCH_SIZE,
            "dependencies": dependency_status(batch, staged.dependencies),
            "added_dependencies": [{"C_id": change["incoming_id"], "requires": change["required_peers"]}
                                   for change in changes if change["required_peers"]],
            "raw_decision": raw, "scientific_receipt": plan.receipt(),
            "next_memory": llm.memory_after_final(staged.source, plan, plan.canonical_ids)}


def revision_retry(staged, error):
    """Offer one format/evidence repair while locking an already legal substitution set."""
    scope = {"errors": str(error), "locked_changes": error.locked}
    message = ("Repair the previous response using the same state, permissions and answer format. "
               "If locked_changes is an array, preserve exactly those outgoing/incoming pairs. "
               "Return the entire corrected answer object.\n" + dumps(scope))
    return [*staged.messages, {"role": "user", "content": message}]


def load_revision_job(path):
    """Validate a staged E/F request for a separately authorized dispatcher."""
    job = read(path)
    match = JOB_ID.fullmatch(path.parent.name)
    if (match is None or not isinstance(job, dict) or set(job) != {"job_id", "kind", "attempt", "binding", "messages"}
            or job["job_id"] != path.parent.name or job["kind"] != "formal"
            or type(job["attempt"]) is not int or job["attempt"] != int(match[3] is not None)):
        raise ValueError("invalid E/F outbox identity")
    binding, messages = job["binding"], job["messages"]
    prompt = PROMPT.read_text(encoding="utf-8").strip()
    if (not isinstance(binding, dict) or binding.get("schema_version") != SCHEMA
            or binding.get("arm") != match[1] or binding.get("seed") != int(match[2]) or binding.get("round") != 0
            or not isinstance(messages, list) or len(messages) != 2 + job["attempt"]
            or any(not isinstance(message, dict) or set(message) != {"role", "content"}
                   or not isinstance(message["content"], str) for message in messages)
            or [message["role"] for message in messages] != ["system", "user"] + ["user"] * job["attempt"]
            or messages[0]["content"] != prompt or binding.get("prompt_sha256") != digest(prompt)
            or binding.get("base_messages_sha256") != digest(messages[:2])):
        raise ValueError("invalid E/F messages or state binding")
    payload = json.loads(messages[1]["content"])
    common = {key: item for key, item in payload.items() if key != "numerical_diagnostics"}
    if (("numerical_diagnostics" in payload) != (binding["arm"] == "F")
            or binding.get("wire_packet_sha256") != digest(payload)
            or binding.get("common_revision_input_sha256") != digest(common)):
        raise ValueError("E/F common or numerical input binding changed")
    return job
