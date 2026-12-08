from datetime import datetime
from decimal import Decimal

import pytest

from research.scientific_active_learning_agent_20261207.provider_jobs import job_identity
from research.scientific_active_learning_agent_20261207.provider_stops import (
    active_provider_stop, isolate_timeout, record_stop, same_cell_isolated,
)
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, once, read

JOB = "agent-formal-P1-157-r0-submit"
MISSING_JOB = "agent-formal-H1-6101-r0-submit"


def _stop(journal, *, model="gpt-6.2-astra", name=JOB, error="timeout", reply_fields=None):
    saved = journal / "jobs" / name
    stop = {"job_id": name, "request_sha256": "a" * 64, "status": "stopped",
            "provider_error": error, "ambiguous": True}
    record_stop(journal, stop)
    once(journal / "provider_model_lock.json", {"served_model": "gpt-6.2-astra",
                                                "requested_model": "gpt-6.2-astra@effort:xhigh",
                                                "reported_reasoning_effort": "xhigh"})
    request_id = "client-a"
    metadata = {"client_request_id": request_id, "provider_request_id": "provider-a"}
    payload = {"store": False, "stream": True, "model": "gpt-6.2-astra@effort:xhigh", "reasoning": {"effort": "xhigh"}}
    once(saved / "provider_reply.json", {**stop, **metadata, "error": error,
                                         "wire_mode": "responses_stream", "key_slot": "key_01",
                                         "budget_charge_units": "4.844288", **(reply_fields or {})})
    once(saved / "reservation.json", {"job_id": name, "request_sha256": "a" * 64,
                                       "wire_mode": "responses_stream", "credential_slot": "key_01",
                                       "reserved_units": "4.844288"})
    once(saved / "dispatched_request.json", {"request_id": request_id, "payload": payload,
                                              "payload_sha256": digest(payload)})
    once(saved / "request_dispatched.json", metadata)
    once(saved / "http_headers.json", {**metadata, "http_status": 200})
    once(saved / "sse_created.json", {**metadata, "event_type": "response.created",
                                       "response_id": "response-a", "model": model,
                                       "reported_reasoning_effort": "xhigh"})
    return stop


def test_scopes_timeout_without_releasing_charge_or_provider_stops(tmp_path):
    stop = _stop(tmp_path)
    original = (tmp_path / "provider_stop.json").read_bytes()
    assert active_provider_stop(tmp_path) == stop
    with pytest.raises(ValueError, match="current account"):
        isolate_timeout(tmp_path, JOB, lookup_status=404, available_units=Decimal("10"),
                        remaining_cap=Decimal("20"))
    outcome = isolate_timeout(tmp_path, JOB, lookup_status=404, available_units=Decimal("21"),
                              remaining_cap=Decimal("20"))
    assert active_provider_stop(tmp_path) is None
    assert outcome["budget_charge_units"] == "4.844288"
    assert (tmp_path / "provider_stop.json").read_bytes() == original
    assert same_cell_isolated(tmp_path, job_identity(JOB + "-repair"))
    assert not same_cell_isolated(tmp_path, job_identity("agent-formal-H1-157-r0-plan"))
    subsequent = {**stop, "job_id": "agent-formal-H1-157-r0-plan", "provider_error": "model_mismatch"}
    record_stop(tmp_path, subsequent)
    assert active_provider_stop(tmp_path) == subsequent


def test_mismatched_created_identity_keeps_route_stopped(tmp_path):
    stop = _stop(tmp_path, model="another-model")
    with pytest.raises(ValueError, match="lineage"):
        isolate_timeout(tmp_path, JOB, lookup_status=404, available_units=Decimal("21"),
                        remaining_cap=Decimal("20"))
    assert active_provider_stop(tmp_path) == stop


def test_missing_completion_keeps_charge_and_blocks_all_retries_for_exact_cell(tmp_path):
    stop = _stop(tmp_path, name=MISSING_JOB, error="sse_missing_completion")
    with pytest.raises(ValueError, match="current account"):
        isolate_timeout(tmp_path, MISSING_JOB, lookup_status=200, available_units=Decimal("21"),
                        remaining_cap=Decimal("20"))
    proof = isolate_timeout(tmp_path, MISSING_JOB, lookup_status=404, available_units=Decimal("21"),
                            remaining_cap=Decimal("20"))
    assert proof["provider_error"] == stop["provider_error"] and proof["budget_charge_units"] == "4.844288"
    assert active_provider_stop(tmp_path) is None
    assert same_cell_isolated(tmp_path, job_identity(MISSING_JOB + "-repair"))
    assert not same_cell_isolated(tmp_path, job_identity("agent-formal-H1-887-r0-plan"))
    once(tmp_path / "jobs" / MISSING_JOB / "transport_completed.json", {})
    with pytest.raises(ValueError, match="contrary terminal evidence"):
        active_provider_stop(tmp_path)


@pytest.mark.parametrize("reply_fields", [{"response_id": "completed"}, {"text": "received answer"},
                                          {"usage": {"total_tokens": 100}}])
def test_missing_completion_rejects_any_terminal_content(tmp_path, reply_fields):
    stop = _stop(tmp_path, name=MISSING_JOB, error="sse_missing_completion", reply_fields=reply_fields)
    with pytest.raises(ValueError, match="no-terminal transport"):
        isolate_timeout(tmp_path, MISSING_JOB, lookup_status=404, available_units=Decimal("21"),
                        remaining_cap=Decimal("20"))
    assert active_provider_stop(tmp_path) == stop


DRIFT_JOB = "a1-adaptive-157-r0-final"
PROBE_JOB = "agent-formal-P1-887-r0-plan"
ROUTE_AUTH = {"model_context_tokens": 600_000}
ROUTE_LOCK = {"served_model": "gpt-6.2-astra", "requested_model": "gpt-6.2-astra@effort:xhigh",
              "reported_reasoning_effort": "xhigh", "reported_model_version": None}


def _terminal_wire(journal, name, request_sha, *, effort, output=400, auth=ROUTE_AUTH, fresh_funding=None):
    from research.scientific_active_learning_agent_20261207.provider_stops import _OMITTED_IDENTITY_JOB

    qualified = effort == "xhigh"
    error = "served_model_mismatch" if effort is None else "served_reasoning_effort_mismatch"
    saved = journal / "jobs" / name
    reserved_at = ("2026-12-08T03:00:00+00:00" if name in (DRIFT_JOB, _OMITTED_IDENTITY_JOB)
                   else "2026-12-08T04:00:00+00:00")
    request_id = f"client-{name}"
    base = {"client_request_id": request_id, "provider_request_id": f"provider-{name}"}
    payload = {"model": ROUTE_LOCK["requested_model"], "reasoning": {"effort": "xhigh"},
               "store": False, "stream": True}
    usage = {"input_tokens": 300, "output_tokens": output, "total_tokens": 300 + output}
    raw = {"status": "completed", "id": f"response-{name}", "model": ROUTE_LOCK["served_model"],
           "reasoning": {"effort": effort}, "usage": usage}
    reply = {**base, "job_id": name, "request_sha256": request_sha, "status": "completed" if qualified else "stopped",
             "model": ROUTE_LOCK["served_model"], "response_id": raw["id"], "wire_mode": "responses_stream",
             "key_slot": "key_01", "budget_charge_units": "0.333" if qualified else "4.844288",
             "usage": usage if qualified else {}, "text": "valid answer" if qualified else None}
    if qualified:
        reply["model_identity"] = ROUTE_LOCK
    else:
        reply.update(error=error, ambiguous=False)
    if effort is None:
        del raw["model"], raw["reasoning"]
        reply["model"] = None
        once(saved / "sse_created.json", {**base, "event_type": "response.created", "response_status": "in_progress",
                                           "response_id": raw["id"]})
        once(saved / "transport_completed.json", {**base, "phase": "transport_completed", "usage": usage})
    once(saved / "provider_reply.json", reply)
    reservation = {"job_id": name, "request_sha256": request_sha, "reserved_units": "4.844288",
                   "reserved_at_utc": reserved_at, "credential_slot": "key_01",
                   "wire_mode": "responses_stream", "authorization_sha256": digest(auth)}
    if fresh_funding is not None:
        reservation["balance_evidence_sha256"] = digest(fresh_funding)
    once(saved / "reservation.json", reservation)
    once(saved / "dispatched_request.json", {"binding": {"study_job_id": name}, "request_id": request_id,
                                             "payload": payload, "payload_sha256": digest(payload)})
    once(saved / "request_dispatched.json", base)
    once(saved / "http_headers.json", {**base, "http_status": 200})
    once(saved / "sse_terminal.json", {**base, **usage, "event_type": "response.completed",
                                       "model": raw.get("model"), "response_id": raw["id"],
                                       "reported_reasoning_effort": effort})
    once(saved / "raw_provider_response.json", raw)
    once(saved / "raw_provider_receipt.json", {"provider_request_id": base["provider_request_id"],
                                                "reported_reasoning_effort": effort, "model_version": None,
                                                "raw_response_sha256": digest(raw)})
    if not qualified:
        record_stop(journal, {"job_id": name, "request_sha256": request_sha, "status": "stopped",
                              "provider_error": error, "ambiguous": False})


@pytest.mark.parametrize("effort,output,expected", [("xhigh", 400, True), ("max", 400, False), ("xhigh", 34971, False)])
def test_route_requalification_has_one_independent_purpose_and_preserves_stop(tmp_path, effort, output, expected):
    from research.scientific_active_learning_agent_20261207.provider_stops import (
        bind_route_probe, isolated_cells, release_route_probe, released_credential_pool,
    )
    from research.llm_numerical_revision_stagewise_20261206.gateway import accounting

    once(tmp_path / "provider_model_lock.json", ROUTE_LOCK)
    _terminal_wire(tmp_path, DRIFT_JOB, "a" * 64, effort="max")
    original = (tmp_path / "provider_stop.json").read_bytes()
    assert active_provider_stop(tmp_path)["job_id"] == DRIFT_JOB
    with pytest.raises(ValueError, match="independent"):
        bind_route_probe(tmp_path, DRIFT_JOB, "a1-adaptive-157-r0-plan", "b" * 64, ROUTE_AUTH, 32768)
    binding = bind_route_probe(tmp_path, DRIFT_JOB, PROBE_JOB, "b" * 64, ROUTE_AUTH, 32768)
    with pytest.raises(ValueError, match="immutable receipt differs"):
        bind_route_probe(tmp_path, DRIFT_JOB, "agent-formal-H1-887-r0-plan", "b" * 64, ROUTE_AUTH, 32768)
    _terminal_wire(tmp_path, PROBE_JOB, "b" * 64, effort=effort, output=output)
    if expected:
        release = release_route_probe(tmp_path, binding)
        assert release["qualified_job_id"] == PROBE_JOB
        assert active_provider_stop(tmp_path) is None
        assert same_cell_isolated(tmp_path, job_identity(DRIFT_JOB))
        assert not same_cell_isolated(tmp_path, job_identity(PROBE_JOB))
        assert released_credential_pool(tmp_path) == binding["credential_pool"]
        assert len(isolated_cells(tmp_path)) == 1
    else:
        with pytest.raises(ValueError, match="under-cap Astra/xhigh"):
            release_route_probe(tmp_path, binding)
        assert active_provider_stop(tmp_path)["job_id"] == DRIFT_JOB
        assert released_credential_pool(tmp_path) == "credential_pool"
        assert not same_cell_isolated(tmp_path, job_identity(DRIFT_JOB))
    assert (tmp_path / "provider_stop.json").read_bytes() == original
    rows, charge = accounting(tmp_path)
    assert len(rows) == 2
    assert charge == Decimal("4.844288") + Decimal("0.333" if effort == "xhigh" else "4.844288")


@pytest.mark.parametrize("same_funding_account", [True, False])
def test_omitted_identity_requires_exact_registered_and_funded_positive_probe(tmp_path, same_funding_account):
    from research.scientific_active_learning_agent_20261207.provider_stops import (
        _OMITTED_IDENTITY_JOB, _OMITTED_IDENTITY_PROBE, _OMITTED_IDENTITY_PROBE_SHA, _REQUALIFIED_OMITTED,
        bind_route_probe, release_route_probe, released_credential_pool,
    )

    once(tmp_path / "provider_model_lock.json", ROUTE_LOCK)
    _terminal_wire(tmp_path, _OMITTED_IDENTITY_JOB, "a" * 64, effort=None)
    prior = {"credential_binding_sha256": "1" * 64}
    fresh = {"credential_binding_sha256": "1" * 64 if same_funding_account else "2" * 64,
             "observed_unix": int(datetime.fromisoformat("2026-12-08T03:59:50+00:00").timestamp())}
    for receipt in (prior, fresh):
        once(tmp_path / "balance_evidence" / f"{digest(receipt)}.json", receipt)
    auth = {**ROUTE_AUTH, "budget_checkpoint": {"balance_evidence_sha256": digest(prior)}}
    with pytest.raises(ValueError, match="exact registered independent funded probe"):
        bind_route_probe(tmp_path, _OMITTED_IDENTITY_JOB, _OMITTED_IDENTITY_PROBE, "b" * 64, auth, 32768)
    binding = bind_route_probe(tmp_path, _OMITTED_IDENTITY_JOB, _OMITTED_IDENTITY_PROBE,
                               _OMITTED_IDENTITY_PROBE_SHA, auth, 32768)
    _terminal_wire(tmp_path, _OMITTED_IDENTITY_PROBE, _OMITTED_IDENTITY_PROBE_SHA, effort="xhigh", auth=auth,
                   fresh_funding=fresh)
    if same_funding_account:
        result = release_route_probe(tmp_path, binding)
        assert result["disposition"] == _REQUALIFIED_OMITTED
        assert result["budget_charge_units"] == "4.844288"
        assert active_provider_stop(tmp_path) is None
        assert same_cell_isolated(tmp_path, job_identity(_OMITTED_IDENTITY_JOB + "-repair"))
        assert not same_cell_isolated(tmp_path, job_identity(_OMITTED_IDENTITY_PROBE))
        assert released_credential_pool(tmp_path) == binding["credential_pool"]
    else:
        with pytest.raises(ValueError, match="same qualified account"):
            release_route_probe(tmp_path, binding)
        assert active_provider_stop(tmp_path)["job_id"] == _OMITTED_IDENTITY_JOB


def test_omitted_identity_does_not_authorize_named_alternate_model(tmp_path):
    from research.scientific_active_learning_agent_20261207.provider_stops import _OMITTED_IDENTITY_JOB, _route_stop

    once(tmp_path / "provider_model_lock.json", ROUTE_LOCK)
    _terminal_wire(tmp_path, _OMITTED_IDENTITY_JOB, "a" * 64, effort=None)
    attempt = tmp_path / "jobs" / _OMITTED_IDENTITY_JOB
    raw_path = attempt / "raw_provider_response.json"
    raw = read(raw_path)
    assert "model" not in raw
    raw["model"] = "named-alternate"
    raw_path.write_text(dumps(raw))
    receipt = attempt / "raw_provider_receipt.json"
    receipt.write_text(dumps({**read(receipt), "raw_response_sha256": digest(raw)}))
    for name in ("provider_reply.json", "sse_terminal.json", "sse_created.json"):
        file = attempt / name
        file.write_text(dumps({**read(file), "model": raw["model"]}))
    with pytest.raises(ValueError, match="terminal route evidence"):
        _route_stop(tmp_path, _OMITTED_IDENTITY_JOB)
