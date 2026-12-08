"""P1 continuation binds the submission to the exact completed planning wire."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from research.scientific_active_learning_agent_20261207.track_b_purellm import protocol, runner
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, once, read


@dataclass(frozen=True)
class Stage:
    context: SimpleNamespace
    packet: dict
    messages: list
    binding: dict
    schema: str = "original"


def _stage(columns, *, swapped=False):
    memory = {"latest_feedback": [{"observed_id": "O-001"}]}
    packet = {"observation_columns": columns, "memory": memory}
    if swapped:
        packet = {"memory": memory, "observation_columns": columns}
    messages = [{"role": "system", "content": "scientific task"},
                {"role": "user", "content": dumps(packet)}]
    binding = {"seed": 12203, "round": 2, "base_messages_sha256": digest(messages),
               "wire_packet_sha256": digest(packet)}
    return Stage(SimpleNamespace(round=2, observed={"O-001": {}}), packet, messages, binding)


def test_reuses_exact_p1_plan_and_preserves_its_submission_binding(tmp_path, monkeypatch):
    route = {"key_slot": "key_01", "wire_mode": "responses_stream"}
    original = protocol.planning_stage(_stage(["V1", "V2"]))
    path = runner._job(tmp_path, original, "plan")
    original_bytes = path.read_bytes()
    checksum = runner.sha(path)
    monkeypatch.setitem(runner._ARCHIVED_PLAN_HASHES, path.parent.name, checksum)
    answer = {"bottleneck": "coverage", "feedback_review": "reviewed",
              "observed_evidence_ids": ["O-001"], "competing_explanations": ["sample volume"],
              "allocation": [{"purpose": "test sample volume", "slots": 32}], "stop_or_defer": "defer"}
    once(path.with_name("provider_reply.json"), {**route, "job_id": path.parent.name, "request_sha256": checksum,
         "status": "completed", "model": "gpt-6.2-astra", "response_id": "completed-plan",
         "model_identity": {"reported_reasoning_effort": "xhigh"}, "text": dumps(answer)})

    with pytest.raises(ValueError, match="changed the prompt or scientific packet"):
        runner.stage_calls(tmp_path, _stage(["V2", "V1"], swapped=True), route)
    rebuilt = _stage(["V1", "V2"], swapped=True)
    assert protocol.planning_stage(rebuilt).binding != original.binding
    assert runner.stage_calls(tmp_path, rebuilt, route)[-1] == "SUBMIT_WAITING_FOR_REPLY"

    submission = read(path.parent.with_name("agent-formal-P1-12203-r2-submit") / "request.json")
    assert submission["binding"]["planning_binding_sha256"] == digest(original.binding)
    assert submission["messages"][1] == original.messages[1]
    assert read(path.with_name("scientific_wire_replay.json"))["request_sha256"] == checksum
    assert path.read_bytes() == original_bytes
