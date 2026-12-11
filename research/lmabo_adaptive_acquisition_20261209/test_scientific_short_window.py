"""Mock switched route admission, scoped repair and staged prior-round lineage."""
from types import SimpleNamespace

import pytest

from research.lmabo_adaptive_acquisition_20261209 import scientific_short_window as runner
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, once, read


def staged(tmp_path, index=3, previous=None):
    messages = [{"role": "system", "content": "frozen test"}, {"role": "user", "content": "{}"}]
    packet = {"binding": {"seed": 157, "round": index, "checkpoint_sha256": "a" * 64}, "messages": messages}
    stage = SimpleNamespace(**packet)
    path, job = runner.primary_request(tmp_path, 157, index, packet, previous=previous)
    return stage, path, job


def completed(path, job, *, text="answer", **extra):
    evidence = {
        "job_id": job["job_id"], "request_sha256": runner.history.sha(path), "status": "completed",
        "model": runner.MODEL, "key_slot": runner.KEY_SLOT, "wire_mode": runner.WIRE_MODE, "text": text,
        "response_id": "resp-" + job["job_id"], "provider_request_id": "req-" + job["job_id"],
        "authorization_sha256": "a" * 64, "usage": {"input_tokens": 12, "output_tokens": 30, "total_tokens": 42},
        "model_identity": {"provider": "tremend", "requested_model": runner.MODEL, "served_model": runner.MODEL,
                           "requested_reasoning_effort": runner.EFFORT, "reported_reasoning_effort": runner.EFFORT},
    }
    reply = path.with_name("provider_reply.json")
    once(reply, {**evidence, **extra})
    return reply


def test_only_exact_sol_max_reply_can_reach_scientific_validator(tmp_path, monkeypatch):
    _, path, job = staged(tmp_path)
    completed(path, job, model="gpt-6.2-astra")
    monkeypatch.setattr(runner.history, "assess", lambda *a, **k: pytest.fail("foreign route reached validation"))
    assert runner.receive_decision(None, path, job) == (None, None, "UNAVAILABLE_TRANSPORT")
    assert path.with_name("unavailable.json").is_file()
    assert not path.with_name("accepted_proposal.json").exists()


def test_one_immutable_scoped_repair_and_next_primary_ready_receipt(tmp_path, monkeypatch):
    stage, path, job = staged(tmp_path)
    assert runner.receive_decision(stage, path, job) == (None, None, "WAITING_FOR_PROPOSAL")
    primary_reply = completed(path, job, text="primary")
    rejected = SimpleNamespace(valid=False)
    accepted = SimpleNamespace(valid=True, receipt=lambda: {"valid": True, "canonical_ids": []})

    def assess(current_stage, text, *, prior=None, scope=None):
        assert current_stage is stage
        if text == "repair":
            assert prior is rejected and scope == approved
            return accepted
        assert text == "primary" and prior is None and scope is None
        return rejected

    approved = {"mode": "patch", "repair_id": "a" * 20, "plan_fields": ["batch_review"]}
    correction = {"role": "user", "content": "Only change the authorized field.\n" + dumps(approved)}
    monkeypatch.setattr(runner.history, "assess", assess)
    monkeypatch.setattr(runner.history.llm, "repair_request", lambda *a: (approved, [*stage.messages, correction]))
    assert runner.receive_decision(stage, path, job) == (None, None, "WAITING_FOR_REPAIR")
    repair_path = path.parent.with_name(path.parent.name + "-repair") / path.name
    fix = read(repair_path)
    assert fix["messages"][:2] == job["messages"]
    assert fix["binding"]["repair_scope_sha256"] == digest(approved)
    assert fix["binding"]["primary_request_sha256"] == runner.history.sha(path)
    ready = read(repair_path.with_name("ready.json"))
    assert ready["previous_reply_file_sha256"] == runner.history.sha(primary_reply)
    repaired_reply = completed(repair_path, fix, text="repair")
    result, receipt, status = runner.receive_decision(stage, path, job)
    assert status is None and result is accepted
    assert len(receipt["attempts"]) == 2
    assert receipt["reply_file_sha256"] == runner.history.sha(repaired_reply)
    assert runner.receive_decision(stage, path, job)[1] == receipt
    _, next_path, _ = staged(tmp_path, 4, previous=receipt)
    assert read(next_path.with_name("ready.json"))["previous_request_sha256"] == runner.history.sha(repair_path)
    assert read(next_path.with_name("ready.json"))["previous_reply_file_sha256"] == runner.history.sha(repaired_reply)


def test_replies_cannot_be_transplanted_between_jobs(tmp_path):
    _, path, job = staged(tmp_path)
    completed(path, job, request_sha256="f" * 64)
    with pytest.raises(RuntimeError, match="belongs to another request"):
        runner.bound_reply(path, job)
