"""Frozen-job, paid-reservation and stop tests without a network transport."""

from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from time import time

import pytest

from research.llm_numerical_overnight_20261205.test_llm_protocol import SCALES, first  # noqa: F401
from research.scientific_active_learning_agent_20261207 import gateway
from research.scientific_active_learning_agent_20261207.track_b_purellm import runner as science_runner
from research.scientific_active_learning_agent_20261207.track_b_purellm.test_protocol import DRAFT
from research.scientific_active_learning_agent_20261207.track_c_quantitative_feedback.state import build_learning_state
from research.scientific_active_learning_agent_20261207.track_d_agent.agent import prepare_decision
from research.scientific_active_learning_agent_20261207.track_d_agent.test_agent import _plan
from research.scientific_active_learning_agent_20261207.track_d_agent.tools import Toolset
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import dumps, file_digest, once, read
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import TransportConfig, TransportStop

ROUTE = {"key_slot": "key_01", "wire_mode": "responses_stream"}
IDENTITY = {"served_model": "gpt-6.2-astra", "requested_model": "gpt-6.2-astra@effort:xhigh",
            "provider": "tremend", "requested_reasoning_effort": "xhigh",
            "reported_reasoning_effort": "xhigh", "reported_model_version": None}
CONFIG = TransportConfig("tremend", IDENTITY["requested_model"], IDENTITY["served_model"], "xhigh",
                         "https://example.invalid/v1", 1800, 32768)
TIMEOUTS = SimpleNamespace(total_seconds=30, bridge_margin_seconds=10)


def _authorization(root):
    route = root / "qualification.json"
    lock = root / "model_lock.json"
    once(route, {**ROUTE, "model": IDENTITY["served_model"], "status": "PASS"})
    once(lock, IDENTITY)
    auth = {"scope": gateway.SCOPE, "authorization_reference": "test-scoped research authorization",
            "pricing_evidence": "synthetic quoted rates", "balance_evidence": "synthetic provider balance",
            "billing_units": "test units", "max_spend_units": "7", "available_balance_units": "20",
            "uncached_input_per_million": "3.20", "cached_input_per_million": "0.16",
            "cache_creation_input_per_million": "4.00", "output_per_million": "16.00",
            "model_context_tokens": 600_000, "max_physical_attempts": 3,
            "authorization_expires_unix": int(time()) + 3600,
            "methods": {name: {"seeds": [157], "rounds": 1} for name in ("P1", "H1", "A1")},
            "qualification_sha256": file_digest(route), "model_lock_sha256": file_digest(lock)}
    auth_path = root / "authorization.json"
    once(auth_path, auth)
    assert gateway.load_authorization(auth_path) == auth
    assert gateway.load_route(auth, route, lock)[1] == IDENTITY
    return auth, lock


def _reply(path, raw):
    return {**ROUTE, "model": IDENTITY["served_model"], "model_identity": IDENTITY,
            "response_id": "test-response", "status": "completed", "text": dumps(raw),
            "job_id": path.parent.name, "request_sha256": file_digest(path),
            "usage": {"input_tokens": 2000, "output_tokens": 200}, "budget_charge_units": "0.0096"}


def _parent(path, journal, raw):
    reply = _reply(path, raw)
    paid = journal / "jobs" / path.parent.name
    once(paid / "reservation.json", {"job_id": path.parent.name, "request_sha256": file_digest(path),
                                    "reserved_units": "4.844288"})
    once(paid / "provider_reply.json", reply)
    once(path.with_name("provider_reply.json"), reply)


def _stage_p1(root, first, *, method="P1"):
    quantitative = {"status": "stub awaiting diagnostics"} if method == "H1" else None
    assert science_runner.stage_calls(root, first, ROUTE, method=method, quantitative_state=quantitative)[-1] == "PLAN_WAITING_FOR_REPLY"
    return root / "outbox" / f"agent-formal-{method}-157-r0-plan" / "request.json"


def test_real_p1_paired_h1_and_parent_bytes(tmp_path, first):
    p1 = _stage_p1(tmp_path, first)
    h1 = _stage_p1(tmp_path, first, method="H1")
    _, pure, p1sha = gateway.load_job(p1)
    hybrid, conditioned, h1sha = gateway.load_job(h1)
    assert p1sha == file_digest(p1) and h1sha == file_digest(h1)
    assert (pure.method, conditioned.method) == ("P1", "H1")
    hybrid["messages"][1]["content"] = '{"quantitative_learning_state": {"status": "changed"}}'
    broken_h1 = tmp_path / "broken" / h1.parent.name / h1.name
    once(broken_h1, hybrid)
    with pytest.raises(ValueError, match="wire packet"):
        gateway.load_job(broken_h1)

    journal = tmp_path / "journal"
    _parent(p1, journal, DRAFT)
    assert science_runner.stage_calls(tmp_path, first, ROUTE)[-1] == "SUBMIT_WAITING_FOR_REPLY"
    final = p1.parent.with_name("agent-formal-P1-157-r0-submit") / "request.json"
    job, identity, _ = gateway.load_job(final)
    assert gateway.ready(final, journal, job, identity, IDENTITY)
    p1.write_bytes(p1.read_bytes() + b" ")
    with pytest.raises(ValueError, match="parent request bytes"):
        gateway.ready(final, journal, job, identity, IDENTITY)


def test_a1_gateway_resolves_only_the_traced_paid_plan(tmp_path, first):
    context = first.context
    features = build_learning_state(context.candidates.values(), context.observed.values(), [], SCALES,
                                    checkpoint=context.checkpoint)
    tools = Toolset(context, features, {})
    directory, outbox, journal = (tmp_path / name for name in ("state", "outbox", "journal"))
    prepare_decision(directory, outbox, first, tools, ROUTE)
    plan = outbox / "a1-adaptive-157-r0-plan" / "request.json"
    initial, _, _ = gateway.load_job(plan)
    _parent(plan, journal, _plan())
    prepare_decision(directory, outbox, first, tools, ROUTE)
    final = outbox / "a1-adaptive-157-r0-final" / "request.json"
    job, identity, _ = gateway.load_job(final)
    assert gateway.ready(final, journal, job, identity, IDENTITY)
    assert job["binding"]["source_state_sha256"] == initial["binding"]["source_state_sha256"]
    shadow_outbox = tmp_path / "shadow" / final.parent.name / final.name
    once(shadow_outbox, job)
    assert not gateway.ready(shadow_outbox, journal, job, identity, IDENTITY)


def test_reservation_uses_verified_ceiling_and_cache_creation_bound(tmp_path):
    auth, _ = _authorization(tmp_path)
    journal = tmp_path / "journal"
    once(journal / "paid_authorization.json", auth)
    identity = gateway.job_identity("a1-adaptive-157-r0-plan")
    assert gateway.reservation_amount(journal, auth, CONFIG, identity) == Decimal("4.844288")
    with pytest.raises(TransportStop, match="authorized spend"):
        gateway.reservation_amount(journal, {**auth, "max_spend_units": "4"}, CONFIG, identity)
    with pytest.raises(TransportStop, match="outside"):
        gateway.reservation_amount(journal, auth, CONFIG, gateway.job_identity("a1-adaptive-887-r0-plan"))
    saved = journal / "jobs" / "agent-formal-P1-157-r0-plan"
    once(saved / "reservation.json", {"job_id": saved.name, "reserved_units": "1.00"})
    with pytest.raises(TransportStop, match="unresolved"):
        gateway.reservation_amount(journal, auth, CONFIG, identity)
    once(saved / "provider_reply.json", {"budget_charge_units": "1.00"})
    with pytest.raises(TransportStop, match="physical-call"):
        gateway.reservation_amount(journal, {**auth, "max_physical_attempts": 1}, CONFIG, identity)


class FakePool:
    @contextmanager
    def attempt(self, _prepared, _config, *, pause):
        assert not pause()
        yield ROUTE["key_slot"]


def test_stopped_physical_attempt_cannot_be_resubmitted(tmp_path, first, monkeypatch):
    auth, model_lock = _authorization(tmp_path)
    journal = tmp_path / "journal"
    once(journal / "paid_authorization.json", auth)
    p1, h1 = _stage_p1(tmp_path, first), _stage_p1(tmp_path, first, method="H1")
    calls = []

    def stop(saved, prepared, record, _auth, config, _timeouts, _lock):
        calls.append(prepared["request_id"])
        assert (saved / "reservation.json").is_file()
        assert config.wire_mode == "responses_stream"
        return {"job_id": record["job_id"], "request_sha256": record["request_sha256"], "status": "stopped",
                "error": "served_reasoning_effort_mismatch", "ambiguous": True, "response_id": "wrong-effort",
                "budget_charge_units": record["reserved_units"]}

    monkeypatch.setattr(gateway.provider, "_submit", stop)
    deadline = int(time()) + 3600
    for path in (p1, p1, h1):
        with pytest.raises(TransportStop, match="stopped"):
            gateway.dispatch(path, journal, auth, CONFIG, TIMEOUTS, FakePool(), model_lock, deadline=deadline)
    assert len(calls) == 1
    status = gateway._public_status(journal)
    assert status["physical_attempts"] == 1
    assert status["budget_charge_units"] == "4.844288"
    assert status["stop"]["provider_error"] == "served_reasoning_effort_mismatch"


def test_ambiguous_reservation_recovers_no_second_send(tmp_path, first, monkeypatch):
    auth, lock = _authorization(tmp_path)
    journal = tmp_path / "journal"
    once(journal / "paid_authorization.json", auth)
    request = _stage_p1(tmp_path, first)

    def crashed(*args):
        raise RuntimeError("simulated process interruption during provider POST")

    monkeypatch.setattr(gateway.provider, "_submit", crashed)
    deadline = int(time()) + 3600
    with pytest.raises(RuntimeError, match="interruption"):
        gateway.dispatch(request, journal, auth, CONFIG, TIMEOUTS, FakePool(), lock, deadline=deadline)
    with pytest.raises(TransportStop, match="lacks terminal evidence"):
        gateway.dispatch(request, journal, auth, CONFIG, TIMEOUTS, FakePool(), lock, deadline=deadline)
    assert gateway._public_status(journal)["physical_attempts"] == 1


def test_follow_on_scope_keeps_prior_physical_cost_and_parent(tmp_path, first):
    auth, _ = _authorization(tmp_path)
    original = {**auth, "max_physical_attempts": 1, "max_spend_units": "4.844288"}
    journal = tmp_path / "journal"
    gateway.bind_authorization(journal, original)
    request = _stage_p1(tmp_path, first)
    _parent(request, journal, DRAFT)
    assert science_runner.stage_calls(tmp_path, first, ROUTE)[-1] == "SUBMIT_WAITING_FOR_REPLY"
    follow_on = {**auth, "max_physical_attempts": 2}
    with pytest.raises(TransportStop, match="explicit cumulative extension"):
        gateway.bind_authorization(journal, follow_on)
    with pytest.raises(TransportStop, match="verified route and tariff"):
        gateway.bind_authorization(journal, {**follow_on, "output_per_million": "20"}, extend=True)
    gateway.bind_authorization(journal, follow_on, extend=True)
    gateway.bind_authorization(journal, follow_on, extend=True)
    summary = gateway._public_status(journal)
    assert summary["physical_attempts"] == 1
    assert summary["authorization_extensions"] == 1
    assert summary["max_physical_attempts"] == 2
    assert summary["budget_charge_units"] == "0.0096"
    submit = request.parent.with_name("agent-formal-P1-157-r0-submit") / "request.json"
    job, identity, _ = gateway.load_job(submit)
    assert gateway.ready(submit, journal, job, identity, IDENTITY)
    assert gateway.reservation_amount(journal, follow_on, CONFIG, identity) == Decimal("4.844288")
