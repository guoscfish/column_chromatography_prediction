from copy import deepcopy
from pathlib import Path
import json

import pytest

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import load_historical
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import file_digest, once
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import TransportConfig, TransportStop

from research.llm_numerical_overnight_20261205 import gateway_dispatch as gateway, llm_protocol as llm

ROOT = Path(__file__).resolve().parents[2]
SCALES = {"V1": 6.503, "V2": 13.1585}


@pytest.fixture(scope="module")
def first():
    return llm.stage_proposal(ROOT, load_historical(ROOT, 157, 0), endpoint_scales=SCALES)


def proposal(stage, selected=None):
    ids = list(stage.context.candidates)[:32] if selected is None else selected
    return {"candidate_ids": ids, "batch_reason": "Cover the joint structure and condition range.",
            "notes": [{"candidate_id": alias, "purpose": "Measure elution response in a sparse region.",
                       "evidence": [], "hypothesis_id": None} for alias in ids],
            "feedback_interpretation": "NO_PRIOR_BATCH", "hypothesis_updates": [],
            "batch_review": "Contrast underrepresented conditions and reduce duplicates."}


def test_wire_and_scientific_output(first):
    wire = json.loads(first.messages[1]["content"])
    assert (wire["candidate_count"], wire["observed_count"]) == (2997, 333)
    assert "V1_ml" not in wire["table_columns"]["candidates"]
    assert "V2_ml" not in wire["table_columns"]["candidates"]
    assert not wire["memory"]["latest_feedback_ids"]
    assert "IVR" not in first.messages[0]["content"]
    raw = proposal(first)
    decoded = llm.assess_proposal(first, json.dumps(raw))
    assert decoded.valid and len(decoded.canonical_ids) == 32
    assert all(choice["molecule_id"] and choice["condition_anchor"] for choice in decoded.plan["choices"])
    assert decoded.plan["batch_review"] == raw["batch_review"]
    assert not llm.assess_proposal(first, '{"candidate_ids":[],"candidate_ids":[]}').valid
    assert not llm.assess_proposal(first, {**raw, "candidate_ids": [*raw["candidate_ids"], raw["candidate_ids"][0]]}).valid


def test_preserves_the_full_joint_review(first):
    raw = proposal(first)
    raw["batch_review"] = ("Contrast underrepresented conditions while keeping physical anchors. " * 31)[:2001]
    assert len(raw["batch_review"]) == 2001
    decision = llm.assess_proposal(first, raw)
    assert decision.valid and decision.plan["batch_review"] == raw["batch_review"]
    memory = llm.memory_after_final(first, decision, decision.canonical_ids)
    assert memory["rounds"]["0"]["batch_review"] == raw["batch_review"]


def test_scoped_repair_preserves_valid_ids(first):
    raw = proposal(first)
    notes = raw["notes"]
    notes[0]["purpose"] = ""
    notes[1]["evidence"] = [{"id": "O-9999", "use": "observed"}]
    raw["batch_review"] = ""
    decision = llm.assess_proposal(first, raw)
    scope, messages = llm.repair_request(first, decision)
    assert not decision.valid
    assert scope["slots"] == [0, 1] and scope["replace_candidate_slots"] == [1]
    assert scope["plan_fields"] == ["batch_reason", "batch_review"]
    assert messages[:2] == first.messages
    patch = {"repair_id": scope["repair_id"], "batch_reason": "Probe elution response across conditions.",
             "batch_review": "Retain only useful contrasts and survey a wider input range.",
             "slots": [{"slot": 0, "purpose": "Check solvent coverage to improve interpolated q50."},
                       {"slot": 1, "purpose": "Check underrepresented load effects.", "evidence": []}]}
    revised = llm.assess_proposal(first, patch, prior=decision, scope=scope)
    assert revised.valid and revised.canonical_ids == decision.canonical_ids
    patch["slots"][0]["candidate_id"] = list(first.context.candidates)[-1]
    assert not llm.assess_proposal(first, patch, prior=decision, scope=scope).valid


def test_final_memory_controls_branch_feedback(first):
    later = load_historical(ROOT, 157, 1)
    final_ids = [record["candidate_id"] for record in later.history[0]["records"]]
    initial_proposal = llm.assess_proposal(first, proposal(first))
    assert initial_proposal.valid and set(initial_proposal.canonical_ids) != set(final_ids)
    memory = llm.memory_after_final(first, initial_proposal, final_ids)
    assert [choice["sample_id"] for choice in memory["rounds"]["0"]["selected"]] == final_ids
    actual = llm.stage_proposal(ROOT, later, endpoint_scales=SCALES, snapshot=memory)
    feedback = actual.packet["memory"]["latest_feedback"]
    assert len(feedback) == 32
    assert {actual.context.all_row_ids[row["observed_id"]] for row in feedback} == set(final_ids)
    next_reply = proposal(actual)
    next_reply["feedback_interpretation"] = f"The signed response error at {feedback[0]['observed_id']} suggests testing condition coverage."
    assert llm.assess_proposal(actual, next_reply).valid
    assert not llm.assess_proposal(actual, {**next_reply, "feedback_interpretation": "A later pattern at O-9999."}).valid
    with pytest.raises(ValueError, match="ordered acquired-batch history"):
        llm.stage_proposal(ROOT, later, endpoint_scales=SCALES,
                           snapshot=llm.memory_after_final(first, initial_proposal, initial_proposal.canonical_ids))


def test_read_only_budget_cap_and_interrupted_attempt(tmp_path, first):
    auth = {"scope": "task-d-tremend", "authorization_reference": "offline test",
            "pricing_evidence": "offline test", "available_balance_units": "75.15",
            "max_spend_units": "3", "uncached_input_per_million": "3.20",
            "cached_input_per_million": "0.16", "output_per_million": "16.00",
            "model_context_tokens": 400000}
    config = TransportConfig(**gateway.read(gateway.PROFILE)["transport"])
    data = {"job_id": "seed157", "kind": "qualification", "binding": first.binding,
            "messages": first.messages, "attempt": 0}
    path = tmp_path / "outbox" / "seed157" / "request.json"
    journal = tmp_path / "journal"
    once(path, data)
    assert gateway._load_job(path) == data
    reserved = gateway._reserve(journal, data, file_digest(path), auth, config)
    assert reserved["reserved_units"] == "1.804288"
    once(journal / "jobs" / "seed157" / "reservation.json", reserved)
    with pytest.raises(TransportStop, match="requires|needs gateway reconciliation"):
        gateway._dispatch(path, journal, auth, config, None, None)
    another = deepcopy(data)
    another["job_id"] = "seed887"
    another["binding"]["seed"] = 887
    with pytest.raises(TransportStop, match="remaining verified"):
        gateway._reserve(journal, another, "next", auth, config)


def test_complete_gateway_reply_is_replayed_from_the_journal(tmp_path, first, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import read
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import ProviderReply

    auth = {"max_spend_units": "50", "uncached_input_per_million": "3.20",
            "cached_input_per_million": "0.16", "output_per_million": "16.00", "model_context_tokens": 400000}
    config = TransportConfig(**gateway.read(gateway.PROFILE)["transport"])
    outbox = tmp_path / "outbox" / "seed157"
    path = outbox / "request.json"
    journal = tmp_path / "journal"
    once(path, {"job_id": "seed157", "kind": "qualification", "binding": first.binding,
                "messages": first.messages, "attempt": 0})
    dispatched = []

    def fake_submit(request, config, *, model_lock, **_):
        assert request["payload"]["stream"] is False and request["payload"]["store"] is False
        dispatched.append(request["request_id"])
        once(model_lock, {"served_model": config.served_model})
        return ProviderReply("{}", "fake-response", config.served_model,
                             {"input_tokens": 255000, "output_tokens": 12000, "total_tokens": 267000,
                              "cached_tokens": 220000}, provider_request_id="fake-request")

    monkeypatch.setattr(gateway, "call_responses", fake_submit)
    pool = SimpleNamespace(attempt=lambda *_: nullcontext("key_01"))
    assert gateway._dispatch(path, journal, auth, config, None, pool) == "completed"
    response = read(outbox / "provider_reply.json")
    assert response["request_sha256"] == file_digest(path)
    assert response["key_slot"] == "key_01"
    assert response["estimated_fee_units"] == "0.3392"
    assert response["budget_charge_units"] == "1.008"
    (outbox / "provider_reply.json").unlink()
    assert gateway._dispatch(path, journal, auth, config, None, pool) == "completed"
    assert read(outbox / "provider_reply.json") == response and len(dispatched) == 1


def test_formal_proposal_cannot_switch_away_from_the_qualified_route(tmp_path, first, monkeypatch):
    from research.llm_numerical_overnight_20261205 import task_d

    once(tmp_path / "qualification_release.json", {"key_slot": "key_01", "wire_mode": "responses_stream"})
    directory, request = task_d._job(tmp_path, 157, 0, "B", first)
    once(directory / "provider_reply.json", {
        "request_sha256": file_digest(directory / "request.json"), "job_id": request["job_id"],
        "status": "completed", "model": "gpt-6.2-astra", "response_id": "resp_wrong_slot",
        "key_slot": "key_02", "wire_mode": "responses_stream", "text": "{}",
    })
    monkeypatch.setattr(task_d.llm, "assess_proposal", lambda *_a, **_kw: pytest.fail("must reject before scoring"))
    assert task_d._decision(tmp_path, first, 157, 0, "B") == (None, None)
    assert gateway.read(directory / "unavailable.json")["status"] == "unqualified_route"


def test_recovery_binds_the_exact_staged_message(first):
    from research.llm_numerical_overnight_20261205.resume_task_d import bind_existing_stage
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest

    job_id = "d-formal-shared-157-r0"
    wire = json.loads(first.messages[1]["content"])
    reordered = dict(reversed(list(wire.items())))
    messages = [first.messages[0], {"role": "user", "content": json.dumps(reordered)}]
    request = {"job_id": job_id, "kind": "formal", "attempt": 0, "messages": messages,
               "binding": {**first.binding, "base_messages_sha256": digest(messages)}}
    assert messages != first.messages
    restored = bind_existing_stage(first, request, job_id)
    assert restored.messages == messages and restored.binding == request["binding"]
    assert llm.assess_proposal(restored, proposal(restored)).binding_sha256 == digest(request["binding"])
    reordered["candidate_count"] -= 1
    messages[1]["content"] = json.dumps(reordered)
    request["binding"]["base_messages_sha256"] = digest(messages)
    with pytest.raises(RuntimeError, match="different frozen scientific state"):
        bind_existing_stage(first, request, job_id)


def test_amendment_preserves_global_cap_and_recovers_captured_qualification(tmp_path, first):
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, read
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import make_request

    original = {"scope": "task-d-tremend", "authorization_reference": "offline test",
                "pricing_evidence": "offline test", "available_balance_units": "75.15",
                "max_spend_units": "50", "uncached_input_per_million": "3.20",
                "cached_input_per_million": "0.16", "output_per_million": "16.00",
                "model_context_tokens": 400000}
    amended = {**original, "model_context_tokens": 600000}
    config = TransportConfig(**gateway.read(gateway.PROFILE)["transport"])
    journal = tmp_path / "journal"
    gateway._bind_authorization(journal, original)
    with pytest.raises(ValueError, match="amendment"):
        gateway._bind_authorization(journal, amended)
    with pytest.raises(ValueError, match="amendment"):
        gateway._bind_authorization(journal, {**amended, "max_spend_units": "49"}, "usage receipt")
    gateway._bind_authorization(journal, amended, "matched gateway input 446018")
    gateway._bind_authorization(journal, amended)
    assert read(journal / "paid_authorization.json") == original

    outbox = tmp_path / "outbox" / "seed887"
    path = outbox / "request.json"
    job = {"job_id": "seed887", "kind": "qualification", "binding": first.binding,
           "messages": first.messages, "attempt": 0}
    once(path, job)
    saved = journal / "jobs" / "seed887"
    reservation = gateway._reserve(journal, job, file_digest(path), original, config)
    once(saved / "reservation.json", reservation)
    once(saved / "dispatched_request.json", make_request(first.binding, 0, first.messages, config))
    prior = {"job_id": "seed887", "status": "stopped", "error": "invalid_or_out_of_contract_usage",
             "request_sha256": file_digest(path), "budget_charge_units": reservation["reserved_units"]}
    once(saved / "provider_reply.json", prior)
    once(outbox / "provider_reply.json", prior)
    raw = {"id": "resp_cached", "status": "completed", "model": config.served_model,
           "reasoning": {"effort": "xhigh"},
           "output": [{"type": "message", "content": [{"type": "output_text", "text": "{}"}]}],
           "usage": {"input_tokens": 446018, "output_tokens": 17155, "total_tokens": 463173}}
    once(saved / "raw_provider_response.json", raw)
    once(saved / "raw_provider_receipt.json", {"raw_response_sha256": digest(raw),
                                               "provider_request_id": "existing-provider-request",
                                               "model_version": None, "reported_reasoning_effort": "xhigh"})
    final = gateway._reconcile(path, journal, amended, config)
    assert final["estimated_fee_units"] == "1.7017376"
    assert final["budget_charge_units"] == "1.804288"
    assert read(outbox / "provider_reply.json") == prior
    assert read(outbox / "reconciled_provider_reply.json") == final
    assert gateway._reconcile(path, journal, amended, config) == final


def test_sse_incomplete_preserves_identity_and_reason_without_replay(tmp_path, first, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import read
    from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu.provider import _StreamEvidence

    auth = {"max_spend_units": "50", "uncached_input_per_million": "3.20",
            "cached_input_per_million": "0.16", "output_per_million": "16.00", "model_context_tokens": 600000}
    config = TransportConfig(**{**gateway.read(gateway.PROFILE)["transport"], "wire_mode": "responses_stream"})
    path = tmp_path / "outbox" / "seed157" / "request.json"
    journal = tmp_path / "journal"
    once(path, {"job_id": "seed157", "kind": "qualification", "binding": first.binding,
                "messages": first.messages, "attempt": 0})
    dispatches = []
    diagnostic = SimpleNamespace(id="resp_incomplete", model=config.served_model, status="incomplete",
                                 reasoning=SimpleNamespace(effort="xhigh"), model_extra={},
                                 incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                                 usage=SimpleNamespace(input_tokens=100, output_tokens=17,
                                                       total_tokens=117, input_tokens_details=None,
                                                       output_tokens_details=SimpleNamespace(reasoning_tokens=13)),
                                 output=["scientific text that should never be recorded on failure"])

    def fake_submit(request, _config, *, progress, **_):
        dispatches.append(request["request_id"])
        http = SimpleNamespace(status_code=200, headers={"x-oneapi-request-id": "gateway-001",
                                                         "x-upstream-request-id": "upstream-002",
                                                         "x-model-version": "snapshot-003",
                                                         "authorization": "sk-do-not-save-this"})
        evidence = _StreamEvidence(http, None, lambda phase, **fields: progress({"phase": phase, **fields}))
        evidence.observe(SimpleNamespace(type="response.created", response=diagnostic))
        evidence.observe(SimpleNamespace(type="response.incomplete", response=diagnostic))
        pytest.fail("incomplete terminal must stop the attempt")

    monkeypatch.setattr(gateway, "call_responses", fake_submit)
    pool = SimpleNamespace(attempt=lambda *_: nullcontext("key_01"))
    assert gateway._dispatch(path, journal, auth, config, None, pool) == "stopped"
    saved = journal / "jobs" / "seed157"
    receipt = read(saved / "provider_reply.json")
    terminal = read(saved / "sse_terminal.json")
    assert receipt["error"] == "response.incomplete" and receipt["ambiguous"]
    assert receipt["key_slot"] == "key_01"
    assert receipt["budget_charge_units"] == read(saved / "reservation.json")["reserved_units"]
    assert terminal == receipt["sse_terminal"] and terminal["client_request_id"] == dispatches[0]
    assert terminal["provider_request_id"] == terminal["oneapi_request_id"] == "gateway-001"
    assert terminal["upstream_request_id"] == "upstream-002"
    assert terminal["response_id"] == "resp_incomplete" and terminal["reported_reasoning_effort"] == "xhigh"
    assert terminal["reported_model_version"] == "snapshot-003" and terminal["reasoning_tokens"] == 13
    assert terminal["provider_incomplete_reason"] == "max_output_tokens"
    assert not (saved / "raw_provider_response.json").exists()
    assert "scientific text" not in (saved / "sse_terminal.json").read_text()
    assert "sk-do-not-save-this" not in (saved / "http_headers.json").read_text()
    (path.parent / "provider_reply.json").unlink()
    assert gateway._dispatch(path, journal, auth, config, None, pool) == "stopped"
    assert len(dispatches) == 1


def test_one_extra_qualification_needs_exact_grant_and_cannot_repeat(tmp_path, first, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, read
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import TransportFailure

    auth = {"max_spend_units": "50", "uncached_input_per_million": "3.20",
            "cached_input_per_million": "0.16", "output_per_million": "16.00", "model_context_tokens": 600000}
    profile = gateway.read(gateway.PROFILE)["transport"]
    config = TransportConfig(**{**profile, "wire_mode": "responses_stream"})
    journal = tmp_path / "journal"
    job = {"job_id": "fourth", "kind": "qualification", "binding": first.binding,
           "messages": first.messages, "attempt": 0}
    path = tmp_path / "outbox" / job["job_id"] / "request.json"
    once(path, job)
    grant_path = tmp_path / "grant.json"
    once(grant_path, {"scope": gateway.EXTRA_QUALIFICATION_SCOPE, "authorization_reference": "one diagnostic",
                      "job_id": job["job_id"], "request_sha256": file_digest(path), "key_slot": "key_01",
                      "wire_mode": "responses_stream", "max_attempt_charge_units": "2.45"})
    grant = gateway.load_extra_qualification(grant_path)
    with pytest.raises(TransportStop, match="three prior"):
        gateway._reserve(journal, job, file_digest(path), auth, config, extra_qualification=grant)
    for previous in ("first", "second", "third"):
        root = journal / "jobs" / previous
        once(root / "reservation.json", {"kind": "qualification", "job_id": previous, "attempt": 0,
                                          "request_sha256": digest(previous), "proposal_group": previous,
                                          "reserved_units": "1.804288"})
        once(root / "request_dispatched.json", {"phase": "request_dispatched"})
        once(root / "provider_reply.json", {"status": "stopped", "budget_charge_units": "1.804288"})
    with pytest.raises(TransportStop, match="attempts exhausted"):
        gateway._reserve(journal, job, file_digest(path), auth, config)
    with pytest.raises(TransportStop, match="specified fresh job"):
        gateway._reserve(journal, job, file_digest(path), auth, TransportConfig(**profile), extra_qualification=grant)
    with pytest.raises(TransportStop, match="specified fresh job"):
        gateway._reserve(journal, job, digest("different request bytes"), auth, config, extra_qualification=grant)
    with pytest.raises(TransportStop, match="individual ceiling"):
        gateway._reserve(journal, job, file_digest(path), auth, config,
                         extra_qualification={**grant, "max_attempt_charge_units": "2.44"})
    with pytest.raises(TransportStop, match="remaining verified"):
        gateway._reserve(journal, job, file_digest(path), {**auth, "max_spend_units": "6"}, config,
                         extra_qualification=grant)
    started = []

    def fake_submit(request, _config, **_):
        started.append(request["request_id"])
        raise TransportFailure("response.incomplete", ambiguous=True)

    monkeypatch.setattr(gateway, "call_responses", fake_submit)
    wrong_slot = SimpleNamespace(attempt=lambda *_: nullcontext("key_02"))
    with pytest.raises(TransportStop, match="authorized key_01"):
        gateway._dispatch(path, journal, auth, config, None, wrong_slot, extra_qualification=grant)
    assert not started
    authorized_slot = SimpleNamespace(attempt=lambda *_: nullcontext("key_01"))
    assert gateway._dispatch(path, journal, auth, config, None, authorized_slot, extra_qualification=grant) == "stopped"
    assert read(journal / "extra_qualification_authorization.json") == grant
    assert read(journal / "jobs" / job["job_id"] / "reservation.json")["reserved_units"] == "2.444288"
    assert read(path.parent / "provider_reply.json")["key_slot"] == "key_01"
    assert gateway._dispatch(path, journal, auth, config, None, authorized_slot, extra_qualification=grant) == "stopped"
    assert len(started) == 1
    fifth = {**job, "job_id": "fifth"}
    with pytest.raises(TransportStop, match="three prior"):
        gateway._reserve(journal, fifth, digest(fifth), auth, config,
                         extra_qualification={**grant, "job_id": "fifth", "request_sha256": digest(fifth)})


@pytest.mark.parametrize("interrupted", [None, "after_capture", "without_capture"])
def test_formal_sse_retry_preserves_original_and_recovers_without_duplicate(tmp_path, first, monkeypatch, interrupted):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, read
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.transport_manager import make_request

    name = gateway.FORMAL_TRANSPORT_RETRY_JOB
    auth = {"max_spend_units": "50", "uncached_input_per_million": "3.20",
            "cached_input_per_million": "0.16", "output_per_million": "16.00", "model_context_tokens": 600000}
    config = TransportConfig(**{**gateway.read(gateway.PROFILE)["transport"], "wire_mode": "responses_stream"})
    binding = {**first.binding, "round": 1}
    outbox = tmp_path / "outbox" / name
    path = outbox / "request.json"
    journal = tmp_path / "journal"
    original = journal / "jobs" / name
    once(path, {"job_id": name, "kind": "formal", "binding": binding, "messages": first.messages, "attempt": 0})
    original_request = make_request({**binding, "overnight_job_id": name}, 0, first.messages, config)
    original_sha = file_digest(path)
    once(original / "dispatched_request.json", original_request)
    once(original / "reservation.json", {"job_id": name, "kind": "formal", "attempt": 0, "request_sha256": original_sha,
                                         "proposal_group": digest({"kind": "formal", "binding": binding}),
                                         "credential_slot": "key_01", "wire_mode": "responses_stream",
                                         "reserved_units": "2.444288"})
    once(original / "sse_created.json", {"event_type": "response.created", "response_id": "resp_first",
                                         "model": config.served_model, "reported_reasoning_effort": "xhigh",
                                         "client_request_id": original_request["request_id"]})
    failed = {"job_id": name, "status": "stopped", "error": "sse_missing_completion", "ambiguous": True,
              "request_sha256": original_sha, "budget_charge_units": "2.444288", "key_slot": "key_01",
              "wire_mode": "responses_stream", "client_request_id": original_request["request_id"]}
    once(original / "provider_reply.json", failed)
    once(outbox / "provider_reply.json", failed)
    original_failed_digest = file_digest(original / "provider_reply.json")
    dispatches = []
    raw = {"id": "resp_retry", "status": "completed", "model": config.served_model, "reasoning": {"effort": "xhigh"},
           "output": [{"type": "message", "content": [{"type": "output_text", "text": "{}"}]}],
           "usage": {"input_tokens": 255000, "output_tokens": 12000, "total_tokens": 267000}}
    metadata = {"raw_response_sha256": digest(raw), "provider_request_id": "provider_retry",
                "model_version": None, "reported_reasoning_effort": "xhigh"}

    def fake_submit(request, config, *, model_lock, capture_response, capture_receipt, **_):
        dispatches.append(request["request_id"])
        assert request["payload"] == original_request["payload"]
        assert request["request_id"] != original_request["request_id"]
        if interrupted == "without_capture":
            raise OSError("interrupted without capture")
        capture_receipt(metadata)
        capture_response(raw)
        if interrupted:
            raise OSError("save interrupted after raw response")
        return gateway.recover_completed_response(raw, config, model_lock=model_lock, metadata=metadata)[0]

    monkeypatch.setattr(gateway, "call_responses", fake_submit)
    pool = SimpleNamespace(attempt=lambda *_: nullcontext("key_01"))
    repair = {**read(path), "job_id": name + "-repair", "attempt": 1,
              "messages": first.messages + [{"role": "user", "content": "Only correct authorized fields."}]}
    repair_path = outbox.with_name(repair["job_id"]) / "request.json"
    once(repair_path, repair)

    def reserve_repair(job=repair):
        return gateway._reserve(journal, job, file_digest(repair_path), auth, config, outbox=outbox.parent)

    with pytest.raises(TransportStop, match="initial request's verified completion"):
        reserve_repair()
    with pytest.raises(TransportStop, match="reviewed formal C-157"):
        gateway._retry_formal_transport(outbox.with_name("another") / "request.json", journal, auth, config, None, pool)
    with pytest.raises(TransportStop, match="remaining verified"):
        gateway._retry_formal_transport(path, journal, {**auth, "max_spend_units": "3"}, config, None, pool)
    if interrupted == "without_capture":
        with pytest.raises(OSError, match="interrupted without capture"):
            gateway._retry_formal_transport(path, journal, auth, config, None, pool)
        with pytest.raises(TransportStop, match="already started and needs reconciliation"):
            gateway._retry_formal_transport(path, journal, auth, config, None, pool)
        assert len(dispatches) == 1 and not (outbox / "reconciled_provider_reply.json").exists()
        return
    if interrupted == "after_capture":
        with pytest.raises(OSError, match="save interrupted"):
            gateway._retry_formal_transport(path, journal, auth, config, None, pool)
        assert not (outbox / "reconciled_provider_reply.json").exists()
    assert gateway._retry_formal_transport(path, journal, auth, config, None, pool) == "completed"
    assert gateway._retry_formal_transport(path, journal, auth, config, None, pool) == "completed"
    assert len(dispatches) == 1
    assert file_digest(original / "provider_reply.json") == file_digest(outbox / "provider_reply.json") == original_failed_digest
    sidecar = read(outbox / "reconciled_provider_reply.json")
    assert read(original / "reconciled_provider_reply.json") == sidecar
    assert sidecar["job_id"] == name and sidecar["request_sha256"] == original_sha
    assert sidecar["transport_retry_job_id"] == name + "-transport-retry"
    assert sidecar["budget_charge_units"] == "2.444288" and sidecar["estimated_fee_units"] is None
    rows, total = gateway._accounting(journal)
    assert len(rows) == 2 and str(total) == "3.452288"
    reserved = reserve_repair()
    assert reserved["reconciled_primary_receipt_sha256"] == file_digest(outbox / "reconciled_provider_reply.json")
    assert reserved["reserved_units"] == "2.444288" and reserved["attempt"] == 1

    with pytest.raises(TransportStop, match="initial request's verified completion"):
        reserve_repair({**repair, "job_id": name + "-other-repair"})
    with pytest.raises(TransportStop, match="already has a dispatch reservation"):
        gateway._reserve(journal, read(path), original_sha, auth, config, outbox=outbox.parent)

    retry = original.with_name(name + "-transport-retry")
    for receipt in (path, original / "provider_reply.json", retry / "provider_reply.json",
                    outbox / "reconciled_provider_reply.json"):
        original_bytes = receipt.read_bytes()
        receipt.write_bytes(original_bytes + b" ")
        with pytest.raises(TransportStop, match="initial request's verified completion"):
            reserve_repair()
        receipt.write_bytes(original_bytes)

    with pytest.raises(TransportStop, match="requires the qualified key_01 slot"):
        gateway._dispatch(repair_path, journal, auth, config, None,
                          SimpleNamespace(attempt=lambda *_: nullcontext("key_02")))
    assert len(dispatches) == 1
    assert not (original.with_name(repair["job_id"]) / "reservation.json").exists()

    other = original.with_name("other") / "reservation.json"
    once(other, {"job_id": "other", "kind": "formal", "attempt": 0, "proposal_group": "other",
                 "reserved_units": "45"})
    with pytest.raises(TransportStop, match="remaining verified Task D budget"):
        reserve_repair()
    other.unlink()
    once(original.with_name(repair["job_id"]) / "reservation.json", reserved)
    with pytest.raises(TransportStop, match="already has a dispatch reservation"):
        reserve_repair()


def test_c157_original_charge_settlement_is_offline_immutable_and_bound_to_one_repair(tmp_path, first, monkeypatch, capsys):
    from contextlib import nullcontext
    from dataclasses import replace
    from types import SimpleNamespace

    journal = tmp_path / "journal"
    outbox = tmp_path / "outbox"
    name = gateway.FORMAL_TRANSPORT_RETRY_JOB
    original = journal / "jobs" / name
    repair = gateway.C157_SETTLED_REPAIR_JOB
    auth_path = tmp_path / "auth.json"
    auth = {"scope": "task-d-tremend", "authorization_reference": "fixture", "pricing_evidence": "fixture",
            "max_spend_units": "50", "available_balance_units": "75", "uncached_input_per_million": "3.20",
            "cached_input_per_million": "0.16", "output_per_million": "16", "model_context_tokens": 600000}
    once(auth_path, auth)
    once(journal / "paid_authorization.json", auth)
    primary_path = outbox / name / "request.json"
    once(primary_path, {"job_id": name, "kind": "formal", "attempt": 0,
                        "binding": {**first.binding, "round": 1}, "messages": first.messages})
    primary_sha = file_digest(primary_path)
    stopped = {"job_id": name, "request_sha256": primary_sha, "client_request_id": "initial_client",
               "provider_request_id": "tremend_original", "status": "stopped", "error": "sse_missing_completion",
               "key_slot": "key_01", "wire_mode": "responses_stream", "budget_charge_units": "2.444288"}
    once(original / "provider_reply.json", stopped)
    failure_sha = file_digest(original / "provider_reply.json")
    once(original / "reservation.json", {"job_id": name, "kind": "formal", "attempt": 0,
                                         "proposal_group": "r1", "request_sha256": primary_sha,
                                         "authorization_sha256": gateway.digest(auth), "reserved_units": "2.444288"})
    once(original / "http_headers.json", {"http_status": 200, "provider_request_id": "tremend_original",
                                           "oneapi_request_id": "tremend_original", "client_request_id": "initial_client"})
    once(original / "reconciled_provider_reply.json", {"job_id": name, "status": "completed",
         "provider_request_id": "tremend_retry", "budget_charge_units": "2.444288",
         "reconciles_provider_reply_sha256": failure_sha})
    evidence = tmp_path / "c157_evidence.json"
    once(evidence, {"job_id": name, "request_sha256": primary_sha, "failure_receipt_sha256": failure_sha,
                    "http_status": 200, "provider_request_id": "tremend_original", "upstream_request_id": "upstream_1",
                    "gateway_billed_units": "0.807034"})
    live_source = ROOT / "research/llm_numerical_overnight_20261205/results/task_d/c157_round1_transport_failure.json"
    assert file_digest(live_source) == gateway.C157_SETTLEMENT_SHA256["source_evidence"]
    monkeypatch.setattr(gateway, "C157_SETTLEMENT_SHA256", {
        key: file_digest(evidence if key == "source_evidence" else original / key)
        for key in gateway.C157_SETTLEMENT_SHA256
    })

    binding = {**first.binding, "round": 2}
    job = {"job_id": repair, "kind": "formal", "attempt": 1, "binding": binding,
           "messages": first.messages + [{"role": "user", "content": "Correct the scoped hypothesis."}]}
    repair_path = outbox / repair / "request.json"
    once(repair_path, job)
    repair_sha = file_digest(repair_path)
    monkeypatch.setattr(gateway, "C157_SETTLED_REPAIR_SHA256", repair_sha)
    for row_name, group, kind, fee in (
        (name + "-transport-retry", "transport", "formal_transport_retry", "1.245504"),
        ("qualification-and-other-holds", "other", "qualification", "43.6196768"),
        (repair.removesuffix("-repair"), gateway.digest({"kind": "formal", "binding": binding}), "formal", "0.971664"),
    ):
        row = journal / "jobs" / row_name
        once(row / "reservation.json", {"job_id": row_name, "proposal_group": group, "kind": kind, "attempt": 0,
                                        "reserved_units": fee})
        once(row / "provider_reply.json", {"status": "completed", "budget_charge_units": fee})
    config = TransportConfig(**{**gateway.read(gateway.PROFILE)["transport"], "wire_mode": "responses_stream"})
    with pytest.raises(TransportStop, match="remaining verified Task D budget"):
        gateway._reserve(journal, job, repair_sha, auth, config)

    def offline_only(*_args, **_kwargs):
        pytest.fail("settlement must not enter the SDK or load credentials")

    for api in ("sdk_status", "load_pool", "call_responses"):
        monkeypatch.setattr(gateway, api, offline_only)
    cli = ["--outbox", str(outbox), "--journal", str(journal), "--authorization", str(auth_path)]
    sidecar = original / gateway.C157_SETTLEMENT_NAME
    gateway.main([*cli, "--preview-c157-r1-settlement", str(evidence)])
    preview = json.loads(capsys.readouterr().out)
    assert preview["before_units"] == "48.2811328" and preview["settled_units"] == "46.6438788"
    assert not sidecar.exists()

    for path, reason in ((evidence, "recorded Tremend ledger row"), (original / "http_headers.json", "unchanged original"),
                         (original / "provider_reply.json", "unchanged original"),
                         (primary_path, "original authorized request"), (repair_path, "original authorized request")):
        data = path.read_bytes()
        path.write_bytes(data + b" ")
        with pytest.raises(TransportStop, match=reason):
            gateway.main([*cli, "--register-c157-r1-settlement", str(evidence)])
        assert not sidecar.exists()
        path.write_bytes(data)

    before, _ = gateway._accounting(journal)
    for _ in range(2):
        gateway.main([*cli, "--register-c157-r1-settlement", str(evidence)])
        assert json.loads(capsys.readouterr().out)["remaining_units"] == "3.3561212"
    after, used = gateway._accounting(journal)
    assert [row for row in before if row["job_id"] != name] == [row for row in after if row["job_id"] != name]
    assert file_digest(original / "provider_reply.json") == failure_sha
    changed = next(row for row in after if row["job_id"] == name)
    assert changed["gateway_ledger_verified"] is True and changed["budget_charge_units"] == "0.807034"
    receipt = gateway._reserve(journal, job, repair_sha, auth, config)
    assert receipt["reserved_units"] == "2.444288" and receipt["gateway_settlement_sha256"] == file_digest(sidecar)
    assert str(used + gateway._number(receipt["reserved_units"])) == "49.0881668"
    for candidate, sha in (({**job, "job_id": "different-repair"}, repair_sha), (job, "0" * 64)):
        with pytest.raises(TransportStop, match="only the frozen C-157 R2"):
            gateway._reserve(journal, candidate, sha, auth, config)
    with pytest.raises(TransportStop, match="only the frozen C-157 R2"):
        gateway._reserve(journal, job, repair_sha, auth, replace(config, wire_mode="responses_json"))
    with pytest.raises(TransportStop, match="requires the qualified key_01 slot"):
        gateway._dispatch(repair_path, journal, auth, config, None,
                          SimpleNamespace(attempt=lambda *_: nullcontext("key_02")))
    assert not (journal / "jobs" / repair / "reservation.json").exists()
    once(journal / "jobs" / repair / "reservation.json", receipt)
    with pytest.raises(TransportStop, match="already has a dispatch reservation"):
        gateway._reserve(journal, job, repair_sha, auth, config)
    sidecar.write_text(json.dumps({**gateway.read(sidecar), "settled_budget_charge_units": "0"}))
    with pytest.raises(TransportStop, match="immutable C-157 settlement no longer verifies"):
        gateway._accounting(journal)


def test_feedback_compatibility_keeps_reply_and_round_zero(first):
    from dataclasses import replace

    from research.llm_numerical_overnight_20261205 import resume_task_d as recovery

    newest, prior = list(first.context.observed)[:2]
    candidate = next(iter(first.context.candidates))
    memory = {**first.packet["memory"], "latest_feedback": [{"observed_id": newest}]}
    round2 = replace(first, context=replace(first.context, round=2), binding={**first.binding, "round": 2},
                     packet={**first.packet, "memory": memory})
    raw = proposal(round2)
    raw["feedback_interpretation"] = f"Compare measured changes at {newest} and {prior}. Probe the tradeoff at {candidate}."
    wire_answer = json.dumps(raw)
    frozen = llm.assess_proposal(round2, wire_answer)
    fixed = recovery.assess_resumed_proposal(round2, wire_answer)
    assert not frozen.valid and fixed.valid
    assert frozen.errors == [recovery.FEEDBACK_DIAGNOSTIC]
    assert fixed.proposal == frozen.proposal and fixed.plan == frozen.plan
    assert fixed.canonical_ids == frozen.canonical_ids and fixed.comparisons == frozen.comparisons
    assert fixed.plan["feedback_interpretation"] == raw["feedback_interpretation"]
    assert fixed.receipt()["resume_compatibility"] == "round_2_visible_candidate_feedback_mentions"
    round1 = replace(round2, context=replace(round2.context, round=1), binding={**round2.binding, "round": 1})
    adjusted = recovery.assess_resumed_proposal(round1, wire_answer)
    assert adjusted.valid and adjusted.receipt()["resume_compatibility"] == "round_1_visible_candidate_feedback_mentions"
    assert recovery.assess_resumed_proposal(first, wire_answer).receipt() == llm.assess_proposal(first, wire_answer).receipt()


def test_round2_feedback_keeps_missing_anchors_unknown_roles_and_other_science_errors(first):
    from dataclasses import replace

    from research.llm_numerical_overnight_20261205 import resume_task_d as recovery

    latest, old = list(first.context.observed)[:2]
    candidate = next(iter(first.context.candidates))
    memory = {**first.packet["memory"], "latest_feedback": [{"observed_id": latest}]}
    round2 = replace(first, context=replace(first.context, round=2), binding={**first.binding, "round": 2},
                     packet={**first.packet, "memory": memory})
    raw = proposal(round2)
    for text in (f"Compare {old} and {candidate}.", f"Compare {latest}, O-9999 and {candidate}.",
                 f"Compare {latest}, {candidate} and C-9999.", f"Compare {latest} and C-{latest[2:]}."):
        raw["feedback_interpretation"] = text
        checked = recovery.assess_resumed_proposal(round2, raw)
        assert not checked.valid and recovery.FEEDBACK_DIAGNOSTIC in checked.errors
    raw["feedback_interpretation"] = f"Observe {latest} and probe {candidate}."
    raw["notes"][0]["purpose"] = ""
    checked = recovery.assess_resumed_proposal(round2, raw)
    assert not checked.valid and [error["code"] for error in checked.errors] == ["missing_marginal_purpose"]
    scope, _ = llm.repair_request(round2, checked)
    assert scope["slots"] == [0] and "feedback_interpretation" not in scope["plan_fields"]
    repaired = recovery.assess_resumed_proposal(round2, {"repair_id": scope["repair_id"], "slots": [
        {"slot": 0, "purpose": "Cover an underrepresented condition for elution learning."}]}, prior=checked, scope=scope)
    assert repaired.valid and repaired.canonical_ids == checked.canonical_ids


@pytest.fixture
def round1_sparse_fixture(first):
    from dataclasses import replace
    from types import SimpleNamespace

    latest, old = list(first.context.observed)[:2]
    candidate = next(iter(first.context.candidates))
    memory_packet = {**first.packet["memory"], "latest_feedback": [{"observed_id": latest}]}
    hypotheses = {f"H-{label}": {"version": 1, "archived": False, "current_claim": f"Original {label} proposition.",
                                "supporting_observed_ids": [old], "contradicting_observed_ids": []}
                  for label in ("a", "b", "locked")}
    remembered = SimpleNamespace(hypothesis_view=lambda **_: hypotheses)
    stage = replace(first, context=replace(first.context, round=1), binding={**first.binding, "round": 1},
                    packet={**first.packet, "memory": memory_packet}, memory=remembered)
    raw = proposal(stage)
    raw["feedback_interpretation"] = f"Measured behavior at {latest} motivates testing {candidate}."
    valid = [{"hypothesis_id": identity, "operation": "revise", "expected_version": 1, "claim": saved["current_claim"],
              "supporting_observed_ids": [old, latest], "contradicting_observed_ids": [],
              "revision_reason": "Keep the proposition and add the latest observation.", "basis": "observed_data",
              "status": "unresolved", "confidence": "medium", "unresolved_question": "Will the response generalize?",
              "relevance_to_model_learning": "Represent a relevant elution response."}
             for identity, saved in hypotheses.items()]
    raw["hypothesis_updates"] = [{**entry, "claim": "Changed proposition."} if index < 2 else entry
                                 for index, entry in enumerate(valid)]
    primary = llm.assess_proposal(stage, raw)
    scope, _ = llm.repair_request(stage, primary)
    patch = {"repair_id": scope["repair_id"], "hypothesis_updates": valid[:2],
             "feedback_interpretation": raw["feedback_interpretation"]}
    return stage, raw, primary, scope, patch, valid


def test_round1_sparse_patch_keeps_original_scope_and_locked_slots(round1_sparse_fixture):
    from research.llm_numerical_overnight_20261205 import resume_task_d as recovery
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest

    stage, raw, primary, scope, patch, valid = round1_sparse_fixture
    reopened = recovery.assess_resumed_proposal(stage, json.dumps(raw))
    assert reopened.receipt() == primary.receipt()
    assert llm.repair_request(stage, reopened) == llm.repair_request(stage, primary)
    assert scope["hypothesis_update_slots"] == [0, 1]
    assert llm.assess_proposal(stage, patch, prior=primary, scope=scope).errors == [recovery.SPARSE_PATCH_DIAGNOSTIC]
    accepted = recovery.assess_resumed_proposal(stage, json.dumps(patch), prior=reopened, scope=scope)
    assert accepted.valid and accepted.plan["hypothesis_updates"] == valid
    assert accepted.plan["hypothesis_updates"][2] is reopened.proposal["hypothesis_updates"][2]
    assert accepted.plan["feedback_interpretation"] == patch["feedback_interpretation"]
    assert accepted.canonical_ids == primary.canonical_ids and accepted.comparisons == primary.comparisons
    assert accepted.receipt()["resume_compatibility"] == ["round_1_authorized_sparse_hypothesis_patch",
                                                          "round_1_visible_candidate_feedback_mentions"]
    assert accepted.receipt()["resume_original_diagnostics"] == [recovery.SPARSE_PATCH_DIAGNOSTIC]
    assert accepted.receipt()["resume_repair_scope_sha256"] == digest(scope)


def test_round1_sparse_patch_cannot_move_unknown_duplicate_or_locked_updates(round1_sparse_fixture):
    from research.llm_numerical_overnight_20261205 import resume_task_d as recovery

    stage, _, primary, scope, patch, valid = round1_sparse_fixture
    first, second, locked = valid
    for updates in ([second, first], [first, first], [first, locked],
                    [first, {**second, "hypothesis_id": "H-foreign"}],
                    [first, {**second, "expected_version": 2}],
                    [first, {**second, "expected_version": True}]):
        result = recovery.assess_resumed_proposal(stage, {**patch, "hypothesis_updates": updates}, prior=primary, scope=scope)
        assert not result.valid and result.errors == [recovery.SPARSE_PATCH_DIAGNOSTIC]
    wrong_id = recovery.assess_resumed_proposal(stage, {**patch, "repair_id": "different"}, prior=primary, scope=scope)
    assert not wrong_id.valid and "resume_compatibility" not in wrong_id.receipt()
    actual_error = recovery.assess_resumed_proposal(stage, {**patch, "hypothesis_updates": [
        {**first, "claim": "Another changed proposition."}, second]}, prior=primary, scope=scope)
    assert not actual_error.valid and [error["code"] for error in actual_error.errors] == ["changed_hypothesis_proposition"]


def _sealed_r2_fixture(root, seed, arm):
    from research.llm_numerical_overnight_20261205 import resume_task_d as recovery

    trajectory = root / "phase_D" / "rounds" / f"{arm}-{seed}"
    source, target = trajectory / "round_01", trajectory / "round_02"
    identity = {"seed": seed, "method": recovery.task_d.ARMS[arm], "round": 1, "active_labels": 365,
                "test_truth_access_count": 0}
    batch = [f"{index:020x}" for index in range(32)]
    once(source / "fit_receipt.json", identity)
    once(source / "selection_receipt.json", {**identity, "outgoing_ids": batch,
                                             "fit_receipt_sha256": file_digest(source / "fit_receipt.json")})
    once(source / "reveal_receipt.json", {**identity, "selected_ids_ordered_hash": recovery.task_d.stable_hash(batch),
                                          "selection_receipt_sha256": file_digest(source / "selection_receipt.json"),
                                          "label_access": {"acquisitions_frozen": True, "requested_rows": 32}})
    checkpoint = target / "model" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"fixture sealed checkpoint")
    checkpoint_sha = file_digest(checkpoint)
    once(target / "fit_receipt.json", {**identity, "round": 2, "active_labels": 397, "reused_stage_a": False,
                                       "validation": {"all_outputs_finite": True, "combined_normalized_rmse": 0.78},
                                       "fit": {"checkpoint_sha256": checkpoint_sha}})
    if arm != "A":
        once(target / "llm_state.json", {"seed": seed, "round": 2, "checkpoint": checkpoint_sha})
        once(target / "memory.json", {"seed": seed, "rounds": {"0": {}, "1": {}}})
    return target


def test_r2_subset_requires_all_three_arms_and_preserves_frozen_contract(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from research.llm_numerical_overnight_20261205 import resume_task_d as recovery
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import read

    seeds = (887, 2357, 6101, 12203)
    output = tmp_path / "task_d"
    contract_path = output / "contract.json"
    original = {"seeds": list(recovery.FULL_SEEDS), "budgets": [333, 365, 397, 429], "arms": recovery.task_d.ARMS,
                "gpu_uuid": "GPU-test", "test_truth_access_count": 0}
    once(contract_path, original)
    contract_bytes = contract_path.read_bytes()
    for seed in seeds:
        for arm in recovery.task_d.ARMS:
            if (arm, seed) != ("C", 12203):
                _sealed_r2_fixture(output, seed, arm)
    args = SimpleNamespace(round=2, mode="advance", output=output)
    with pytest.raises(FileNotFoundError):
        recovery.run_r2_subset(args, {}, "GPU-test", seeds)
    assert not (output / "r2_subsets").exists()
    _sealed_r2_fixture(output, 12203, "C")
    runs = []

    def fake_frozen_runner(args, packages, gpu_uuid):
        runs.append(tuple(recovery.task_d.SEEDS))
        recovery.task_d.once(contract_path, {**original, "seeds": list(recovery.task_d.SEEDS)})
        recovery.task_d.atomic_json(output / "status.json", {"status": "COMPLETE", "round": 2,
                                                             "progress": {str(seed): {} for seed in seeds}})
        return "COMPLETE"

    monkeypatch.setattr(recovery, "RUN", fake_frozen_runner)
    assert recovery.run_r2_subset(args, {}, "GPU-test", seeds) == "SUBSET_COMPLETE"
    assert runs == [seeds] and tuple(recovery.task_d.SEEDS) == recovery.FULL_SEEDS
    assert contract_path.read_bytes() == contract_bytes
    assert not (output / "round_2_complete").exists()
    manifest_path = output / "r2_subsets" / "887-2357-6101-12203" / "manifest.json"
    manifest = read(manifest_path)
    status = read(output / "status.json")
    assert status == read(manifest_path.with_name("status.json"))
    assert status["status"] == "PARTIAL" and status["subset_status"] == "SUBSET_COMPLETE" and status["pending_seeds"] == [157]
    assert status["subset_manifest_sha256"] == file_digest(manifest_path)
    assert manifest["contract_sha256"] == file_digest(contract_path) and len(manifest["l397_receipts"]) == 12
    assert recovery.run_r2_subset(args, {}, "GPU-test", seeds) == "SUBSET_COMPLETE"
    assert contract_path.read_bytes() == contract_bytes
    fit_path = output / "phase_D" / "rounds" / "C-12203" / "round_02" / "fit_receipt.json"
    changed = read(fit_path)
    changed["validation"]["combined_normalized_rmse"] = 0.79
    fit_path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="immutable receipt differs"):
        recovery.run_r2_subset(args, {}, "GPU-test", seeds)
    assert runs == [seeds, seeds]


def test_r2_subset_rejects_earlier_modes_and_unknown_duplicate_or_full_seed_lists(tmp_path):
    from types import SimpleNamespace

    from research.llm_numerical_overnight_20261205 import resume_task_d as recovery

    for ambiguous in ("", "9999", "887,887", "2357,887", "887, 2357", "157,887,2357,6101,12203"):
        with pytest.raises(ValueError, match="R2 subset"):
            recovery.parse_subset_seeds(ambiguous)
    assert recovery.parse_subset_seeds("887,2357,6101,12203") == (887, 2357, 6101, 12203)
    assert recovery.parse_subset_seeds("157") == (157,)
    for index, mode in ((0, "stage"), (1, "advance"), (2, "preflight")):
        with pytest.raises(ValueError, match="L397→429"):
            recovery.run_r2_subset(SimpleNamespace(round=index, mode=mode), {}, "GPU-test", (887,))


@pytest.mark.parametrize("candidate_patch", [False, True])
def test_round2_sparse_hypothesis_patch_preserves_authorized_candidate_scope(round1_sparse_fixture, candidate_patch):
    from dataclasses import replace

    from research.llm_numerical_overnight_20261205 import resume_task_d as recovery
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest

    stage, raw, _, _, _, hypotheses = round1_sparse_fixture
    stage = replace(stage, context=replace(stage.context, round=2), binding={**stage.binding, "round": 2})
    raw = deepcopy(raw)
    raw["hypothesis_updates"][1] = hypotheses[1]
    ids = list(raw["candidate_ids"])
    if candidate_patch:
        raw["candidate_ids"][0] = "C-9999"
        raw["notes"][0]["candidate_id"] = "C-9999"
    prior = recovery.assess_resumed_proposal(stage, raw)
    scope, _ = llm.repair_request(stage, prior)
    assert scope["hypothesis_update_slots"] == [0]
    assert scope["slots"] == ([0] if candidate_patch else [])
    patch = {"repair_id": scope["repair_id"], "hypothesis_updates": hypotheses[:1]}
    if candidate_patch:
        patch.update(batch_reason="Restore the valid ordered prediction-learning batch.", slots=[{
            "slot": 0, "candidate_id": ids[0], "purpose": "Measure elution in an underrepresented region."}])
    assert llm.assess_proposal(stage, patch, prior=prior, scope=scope).errors == [recovery.SPARSE_PATCH_DIAGNOSTIC]
    result = recovery.assess_resumed_proposal(stage, json.dumps(patch), prior=prior, scope=scope)
    assert result.valid and [choice["candidate_id"] for choice in result.plan["choices"]] == ids
    assert result.plan["hypothesis_updates"] == hypotheses
    assert all(result.plan["hypothesis_updates"][slot] is prior.proposal["hypothesis_updates"][slot] for slot in (1, 2))
    assert result.receipt()["resume_compatibility"] == ["round_2_authorized_sparse_hypothesis_patch",
                                                        "round_2_visible_candidate_feedback_mentions"]
    assert result.receipt()["resume_repair_scope_sha256"] == digest(scope)
    wrong_id = recovery.assess_resumed_proposal(stage, {**patch, "repair_id": "wrong"}, prior=prior, scope=scope)
    locked = recovery.assess_resumed_proposal(stage, {**patch, "hypothesis_updates": hypotheses[1:2]}, prior=prior, scope=scope)
    unauthorized_slot = {**patch, "slots": [*patch.get("slots", []), {"slot": 1, "candidate_id": ids[-1]}]}
    expanded = recovery.assess_resumed_proposal(stage, unauthorized_slot, prior=prior, scope=scope)
    assert all(not checked.valid and "resume_compatibility" not in checked.receipt()
               for checked in (wrong_id, locked, expanded))
