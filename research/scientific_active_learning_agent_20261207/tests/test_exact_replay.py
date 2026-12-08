"""One exact paid slot, deterministic proof, and replay-aware worker tests without network."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from time import time

import pytest

from research.llm_numerical_overnight_20261205.test_llm_protocol import SCALES, first  # noqa: F401
from research.scientific_active_learning_agent_20261207 import a1_replay_worker as worker, gateway
from research.scientific_active_learning_agent_20261207.provider_stops import (
    active_provider_stop, bind_route_probe, record_stop, release_route_probe, same_cell_isolated,
)
from research.scientific_active_learning_agent_20261207.tests.test_gateway import (
    CONFIG, IDENTITY, ROUTE, TIMEOUTS, FakePool, _authorization, _parent,
)
from research.scientific_active_learning_agent_20261207.track_c_quantitative_feedback.state import build_learning_state
from research.scientific_active_learning_agent_20261207.track_d_agent.agent import prepare_decision
from research.scientific_active_learning_agent_20261207.track_d_agent.test_agent import _plan
from research.scientific_active_learning_agent_20261207.track_d_agent.tools import Toolset
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, file_digest, once, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import TransportStop


def _capture(directory, prepared, reserved, effort):
    name = reserved["job_id"]
    model = IDENTITY["served_model"]
    response_id = "response-" + name
    provider_id = "provider-" + name
    usage = {"input_tokens": 267498, "output_tokens": 34971 if effort != "xhigh" else 1600}
    usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
    progress = {"client_request_id": prepared["request_id"], "provider_request_id": provider_id}
    raw = {"status": "completed", "id": response_id, "model": model, "reasoning": {"effort": effort},
           "usage": usage}
    once(directory / "request_dispatched.json", progress)
    once(directory / "http_headers.json", {**progress, "http_status": 200})
    once(directory / "sse_terminal.json", {**progress, **usage, "event_type": "response.completed",
                                           "response_id": response_id, "model": model,
                                           "reported_reasoning_effort": effort})
    once(directory / "raw_provider_response.json", raw)
    once(directory / "raw_provider_receipt.json", {"raw_response_sha256": digest(raw),
                                                    "reported_reasoning_effort": effort,
                                                    "provider_request_id": provider_id, "model_version": None})
    reply = {**ROUTE, **progress, "job_id": name, "request_sha256": reserved["request_sha256"],
             "model": model, "response_id": response_id}
    if effort == "xhigh":
        return {**reply, "status": "completed", "model_identity": IDENTITY, "usage": usage,
                "text": "{\"scientific\": \"response\"}", "budget_charge_units": "1.123"}
    return {**reply, "status": "stopped", "error": "served_reasoning_effort_mismatch", "ambiguous": False,
            "usage": {}, "text": None, "budget_charge_units": reserved["reserved_units"]}


def _frozen_call(outbox, journal, auth, name, when, *, effort):
    path = outbox / name / "request.json"
    request = read(path)
    prepared = gateway.make_request({**request["binding"], "study_job_id": name}, request["attempt"],
                                    request["messages"], CONFIG)
    directory = journal / "jobs" / name
    once(directory / "dispatched_request.json", prepared)
    reserved = {**ROUTE, "credential_slot": ROUTE["key_slot"], "job_id": name, "request_sha256": file_digest(path),
                "reserved_units": "4.844288", "authorization_sha256": digest(auth), "reserved_at_utc": when.isoformat()}
    once(directory / "reservation.json", reserved)
    reply = gateway._bound_charge(_capture(directory, prepared, reserved, effort), auth)
    once(directory / "provider_reply.json", reply)
    once(path.with_name("provider_reply.json"), reply)
    return path, reply


def _setup(tmp_path, first):
    auth, lock = _authorization(tmp_path)
    auth = {**auth, "max_physical_attempts": 10, "max_spend_units": "72",
            "methods": {"A1": {"seeds": [157], "rounds": 1}, "P1": {"seeds": [887], "rounds": 2}}}
    journal, outbox = tmp_path / "journal", tmp_path / "outbox"
    once(journal / "paid_authorization.json", auth)
    once(journal / "provider_model_lock.json", IDENTITY)
    tools = Toolset(first.context, build_learning_state(
        first.context.candidates.values(), first.context.observed.values(), [], SCALES,
        checkpoint=first.context.checkpoint,
    ), {})
    stage_root = tmp_path / "state"
    prepare_decision(stage_root, outbox, first, tools, ROUTE)
    plan = outbox / "a1-adaptive-157-r0-plan" / "request.json"
    _parent(plan, journal, _plan())
    prepare_decision(stage_root, outbox, first, tools, ROUTE)
    original, wrong = _frozen_call(outbox, journal, auth, worker.ORIGINAL,
                                   datetime.now(timezone.utc) - timedelta(seconds=10), effort="max")
    record_stop(journal, {"job_id": worker.ORIGINAL, "request_sha256": wrong["request_sha256"], "status": "stopped",
                          "provider_error": wrong["error"], "ambiguous": False})
    probe = outbox / worker.QUALIFIED_PLAN / "request.json"
    once(probe, {"binding": {"sythetic_probe_test": True}, "messages": [], "attempt": 0})
    release = bind_route_probe(journal, worker.ORIGINAL, worker.QUALIFIED_PLAN, file_digest(probe), auth, 32768)
    _frozen_call(outbox, journal, auth, worker.QUALIFIED_PLAN,
                 datetime.now(timezone.utc) - timedelta(seconds=5), effort="xhigh")
    release_route_probe(journal, release)
    return auth, lock, journal, outbox, original


@pytest.mark.parametrize("effort", ["xhigh", "max"])
def test_exact_replay_preserves_raw_original_and_creates_only_one_physical_attempt(tmp_path, first, monkeypatch, effort):
    auth, lock, journal, outbox, original = _setup(tmp_path, first)
    calls = []
    old_source = journal / "jobs" / worker.ORIGINAL / "dispatched_request.json"
    frozen = read(old_source)
    old_reply = original.with_name("provider_reply.json").read_bytes()

    def fake_provider(saved, prepared, reserved, _auth, _config, _timeouts, _lock):
        calls.append(prepared["request_id"])
        assert prepared["payload"] == frozen["payload"]
        assert prepared["configuration"] == frozen["configuration"]
        assert prepared["request_id"] != frozen["request_id"]
        assert reserved["job_id"] == worker.PHYSICAL
        return _capture(saved, prepared, reserved, effort)

    monkeypatch.setattr(gateway.provider, "_submit", fake_provider)
    deadline = int(time()) + 3600
    args = original, journal, auth, CONFIG, TIMEOUTS, FakePool(), lock
    if effort == "max":
        with pytest.raises(TransportStop, match="replay stopped"):
            gateway.replay_exact(*args, deadline=deadline)
        assert active_provider_stop(journal)["job_id"] == worker.PHYSICAL
        with pytest.raises(TransportStop, match="qualified route"):
            gateway.replay_exact(*args, deadline=deadline)
        assert not original.with_name(worker.SIDECAR).exists()
    else:
        response = gateway.replay_exact(*args, deadline=deadline)
        assert gateway.replay_exact(*args, deadline=deadline) == response
        assert active_provider_stop(journal) is None
        assert response["exact_replay"]["physical_job_id"] == worker.PHYSICAL
        proof = worker.install(outbox, original.with_name(worker.SIDECAR).read_bytes())
        assert proof["physical_job_id"] == worker.PHYSICAL
        with pytest.raises(ValueError, match="physical response bytes"):
            worker.validate_replayed_reply(outbox, {**response, "text": "modified"})
    assert len(calls) == 1
    assert original.with_name("provider_reply.json").read_bytes() == old_reply
    assert same_cell_isolated(journal, gateway.job_identity(worker.ORIGINAL))
    rows, fee = gateway.accounting(journal)
    assert len(rows) == 4
    assert fee > Decimal("4.844288")
