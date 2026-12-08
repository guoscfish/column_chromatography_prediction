"""Exercise the file-only relay without opening an SSH connection."""

import json
import subprocess
import sys

import pytest

from research.llm_numerical_overnight_20261205.test_llm_protocol import first  # noqa: F401
from research.scientific_active_learning_agent_20261207 import relay
from research.scientific_active_learning_agent_20261207.track_b_purellm import runner
from research.scientific_active_learning_agent_20261207.track_b_purellm.test_protocol import DRAFT
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import dumps, file_digest, once, read

SCOPE = {"method": "P1", "seed": 157, "round": 0}
ROUTE = {"key_slot": "key_01", "wire_mode": "responses_stream"}


def test_roundtrip_stages_next_phase_without_changing_paid_bytes(tmp_path, first):
    remote = tmp_path / "worker"
    local = tmp_path / "mirror"
    journal = tmp_path / "paid"
    runner.stage_calls(remote, first, ROUTE)
    runner.stage_calls(remote, first, ROUTE, method="H1", quantitative_state={"scope": "test"})
    plan = "agent-formal-P1-157-r0-plan"
    outgoing = relay.prepare_local(local, journal, SCOPE)
    incoming = relay.exchange_remote(remote / "outbox", SCOPE, outgoing)
    assert relay.accept_local(local, outgoing, incoming) == {"fetched": [plan], "delivered": []}
    assert not (local / "agent-formal-H1-157-r0-plan").exists()
    plan_request = local / plan / "request.json"
    assert plan_request.read_bytes() == (remote / "outbox" / plan / "request.json").read_bytes()
    request_sha = file_digest(plan_request)
    paid = journal / "jobs" / plan
    once(paid / "reservation.json", {"job_id": plan, "request_sha256": request_sha})
    once(paid / "provider_reply.json", {
        **ROUTE, "status": "completed", "job_id": plan, "request_sha256": request_sha,
        "response_id": "mock-paid", "model": "gpt-6.2-astra", "text": dumps(DRAFT),
        "model_identity": {"reported_reasoning_effort": "xhigh"},
    })
    outgoing = relay.prepare_local(local, journal, SCOPE)
    incoming = relay.exchange_remote(remote / "outbox", SCOPE, outgoing)
    assert relay.accept_local(local, outgoing, incoming) == {"fetched": [], "delivered": [plan]}
    assert (paid / "provider_reply.json").read_bytes() == (remote / "outbox" / plan / "provider_reply.json").read_bytes()
    assert runner.stage_calls(remote, first, ROUTE)[-1] == "SUBMIT_WAITING_FOR_REPLY"
    outgoing = relay.prepare_local(local, journal, SCOPE)
    incoming = relay.exchange_remote(remote / "outbox", SCOPE, outgoing)
    final = "agent-formal-P1-157-r0-submit"
    assert relay.accept_local(local, outgoing, incoming) == {"fetched": [final], "delivered": [plan]}
    assert (local / final / "request.json").read_bytes() == (remote / "outbox" / final / "request.json").read_bytes()
    verify = read(local / final / "request.json")
    assert verify["binding"]["planning_reply_sha256"] == file_digest(paid / "provider_reply.json")
    outgoing = relay.prepare_local(local, journal, SCOPE)
    incoming = relay.exchange_remote(remote / "outbox", SCOPE, outgoing)
    assert relay.accept_local(local, outgoing, incoming) == {"fetched": [], "delivered": [plan]}


def test_changed_source_or_unknown_scope_stops_before_receipt_write(tmp_path, first):
    remote = tmp_path / "worker"
    local = tmp_path / "mirror"
    journal = tmp_path / "paid"
    runner.stage_calls(remote, first, ROUTE)
    outgoing = relay.prepare_local(local, journal, SCOPE)
    incoming = relay.exchange_remote(remote / "outbox", SCOPE, outgoing)
    irrelevant = "agent-formal-H1-157-r0-plan"
    packet = incoming["requests"]["agent-formal-P1-157-r0-plan"]
    with pytest.raises(ValueError, match="outside the requested"):
        relay.accept_local(local, outgoing, {**incoming, "requests": {irrelevant: packet}})
    relay.accept_local(local, outgoing, incoming)
    outgoing = relay.prepare_local(local, journal, SCOPE)
    path = remote / "outbox" / "agent-formal-P1-157-r0-plan" / "request.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="exact known local bytes"):
        relay.exchange_remote(remote / "outbox", SCOPE, outgoing)
    assert not path.with_name("provider_reply.json").exists()


def test_eit_exchange_works_with_no_site_packages(tmp_path, first):
    remote = tmp_path / "worker"
    runner.stage_calls(remote, first, ROUTE)
    outgoing = {"scope": SCOPE, "known": {}, "replies": {}}
    result = subprocess.run(
        [sys.executable, "-S", "-m", relay.MODULE, "exchange", "--outbox", str(remote / "outbox"),
         "--method", "P1", "--seed", "157", "--round", "0"],
        input=dumps(outgoing), text=True, capture_output=True, check=True,
    )
    source = remote / "outbox" / "agent-formal-P1-157-r0-plan" / "request.json"
    received = json.loads(result.stdout)
    assert received["requests"][source.parent.name]["sha256"] == file_digest(source)
    source.write_bytes(source.read_bytes() + b" ")
    with pytest.raises(ValueError, match="canonical request"):
        relay.exchange_remote(remote / "outbox", SCOPE, outgoing)


def test_ssh_failure_diagnostics_omit_raw_remote_stderr():
    details = "private-header\nImportError: cannot import name 'gateway_dispatch'\nprivate-packet"
    failed = subprocess.CalledProcessError(1, ["ssh"], stderr=details)
    assert relay._exchange_failure(failed) == "EIT Python import failed; check the deployed exchange sources and Python path"
    missing = subprocess.CalledProcessError(
        1, ["ssh"], stderr="private-header\nModuleNotFoundError: No module named 'research.exchange'\nprivate-packet",
    )
    summary = relay._exchange_failure(missing)
    assert "research.exchange" in summary
    assert "private-" not in summary
