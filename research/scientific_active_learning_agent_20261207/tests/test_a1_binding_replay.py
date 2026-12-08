"""Regression for exact A1 replay after legacy string key order changes."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from research.scientific_active_learning_agent_20261207.track_d_agent import agent, run
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, file_digest, once, read

ROUTE = {"key_slot": "key_01", "wire_mode": "responses_stream"}
PLAN_ID = "a1-adaptive-887-r1-plan"


@dataclass(frozen=True)
class Stage:
    context: SimpleNamespace
    messages: list
    binding: dict


def _stage(packet):
    messages = [{"role": "system", "content": "scientific task"},
                {"role": "user", "content": dumps(packet)}]
    return Stage(SimpleNamespace(seed=887, round=1, checkpoint="f" * 64), messages,
                 {"base_messages_sha256": digest(messages), "wire_packet_sha256": digest(packet)})


def _plan(packet):
    return agent._messages(agent.PLAN_PROMPT, {"scientific_state": packet})


def _paid(root, tools, monkeypatch):
    packet = {"memory": {"hypothesis": {"version": 1, "claim": "recorded"}}, "observed": ["O-0001"]}
    old = _stage(packet)
    directory, _ = agent._job(root, old, tools, "plan", _plan(packet), ROUTE)
    path = directory / "request.json"
    checksum = file_digest(path)
    monkeypatch.setitem(run._ARCHIVED_PLAN_HASHES, PLAN_ID, checksum)
    once(directory / "provider_reply.json", {**ROUTE, "job_id": PLAN_ID, "request_sha256": checksum,
         "status": "completed", "model": "gpt-6.2-astra", "response_id": "test-completion",
         "model_identity": {"reported_reasoning_effort": "xhigh"}, "text": "{}"})
    same = _stage({"observed": ["O-0001"], "memory": {"hypothesis": {"claim": "recorded", "version": 1}}})
    assert digest(old.binding) != digest(same.binding)
    return packet, same, path, checksum


def test_replays_exact_paid_plan_and_preserves_source_stamp_for_new_final(tmp_path, monkeypatch):
    tools = SimpleNamespace(source="a" * 64)
    packet, same, path, checksum = _paid(tmp_path, tools, monkeypatch)
    before = path.read_bytes()
    stamp = read(path)["binding"]["scientific_source_sha256"]
    final_packet = {"scientific_state": packet, "scientific_plan": {"tool_calls": []},
                    "plan_ancestry": {"job_id": PLAN_ID, "request_sha256": checksum}}
    for _ in range(2):
        with run._stable_provider_binding(same, tmp_path, ROUTE) as stable:
            _, reply = agent._job(tmp_path, stable, tools, "plan", _plan(packet), ROUTE)
            assert reply["request_sha256"] == checksum
            assert digest(stable.binding) != stamp
            final, _ = agent._job(tmp_path, stable, tools, "final", agent._messages("task", final_packet), ROUTE)
            assert read(final / "request.json")["binding"]["scientific_source_sha256"] == stamp
    assert path.read_bytes() == before
    for directory in (path.parent, final):
        audit = read(directory / "scientific_source_replay.json")
        assert audit["frozen_scientific_source_sha256"] == stamp
        assert audit["changed_field"] == "binding.scientific_source_sha256"
        assert audit["plan_request_sha256"] == checksum


@pytest.mark.parametrize("changed", ["semantic", "source", "stored"])
def test_rejects_changes_outside_single_approved_binding_field(tmp_path, monkeypatch, changed):
    tools = SimpleNamespace(source="a" * 64)
    packet, same, path, _ = _paid(tmp_path, tools, monkeypatch)
    if changed == "semantic":
        packet = {**packet, "observed": ["O-0002"]}
        expected = "differs beyond"
    elif changed == "source":
        tools.source = "b" * 64
        expected = "differs beyond"
    else:
        monkeypatch.setitem(run._ARCHIVED_PLAN_HASHES, PLAN_ID, "e" * 64)
        expected = "independently verified"
    with pytest.raises(ValueError, match=expected):
        with run._stable_provider_binding(same, tmp_path, ROUTE) as stable:
            agent._job(tmp_path, stable, tools, "plan", _plan(packet), ROUTE)
    assert not path.with_name("scientific_source_replay.json").exists()


def test_future_internal_source_is_canonical_across_raw_upstream_key_order(tmp_path):
    first = _stage({"b": 2, "a": 1})
    second = _stage({"a": 1, "b": 2})
    assert first.binding["base_messages_sha256"] != second.binding["base_messages_sha256"]
    first = replace(first, context=SimpleNamespace(seed=157, round=1))
    second = replace(second, context=first.context)
    with run._stable_provider_binding(first, tmp_path, ROUTE) as stable_one:
        pass
    with run._stable_provider_binding(second, tmp_path, ROUTE) as stable_two:
        pass
    assert stable_one.messages == stable_two.messages
    assert digest(stable_one.binding) == digest(stable_two.binding)
