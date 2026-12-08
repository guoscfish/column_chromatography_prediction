"""Validate coordinator scheduling and EIT proofs with no network calls."""

from decimal import Decimal

import pytest

from research.scientific_active_learning_agent_20261207 import coordinator
from research.scientific_active_learning_agent_20261207.provider_stops import isolate_timeout
from research.scientific_active_learning_agent_20261207.tests.test_provider_stops import JOB, _stop
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import file_digest, once

SEEDS = coordinator.SEEDS
GPU = "GPU-96f867df-160e-9c31-0c4c-de29195f6d70"
AUTH = {"max_physical_attempts": 45,
        "methods": {method: {"seeds": list(SEEDS), "rounds": 2} for method in coordinator.METHODS}}


def _snapshot(jobs=()):
    return {"completed": {f"{method}-{seed}": 0 for method in coordinator.METHODS for seed in SEEDS},
            "jobs": {name: {"request_sha256": "a" * 64, "reply": None, "reply_sha256": None, "invalid": False}
                     for name in jobs}}


def test_coordinator_round_robin_respects_early_matched_round_and_cash_scope(tmp_path):
    ready = ("agent-formal-H1-157-r0-plan", "a1-adaptive-157-r0-plan", "agent-formal-P1-887-r0-plan")
    snapshot = _snapshot(ready)
    snapshot["completed"]["P1-157"] = 1
    action = coordinator.choose_action(snapshot, tmp_path, tmp_path, AUTH, paid_possible=True)
    assert (action.kind, action.job_id) == ("sync", ready[0])
    path = tmp_path / ready[0] / "request.json"
    once(path, {"toy": True})
    snapshot["jobs"][ready[0]]["request_sha256"] = file_digest(path)
    action = coordinator.choose_action(snapshot, tmp_path, tmp_path, AUTH, paid_possible=True)
    assert (action.kind, action.job_id) == ("dispatch", ready[0])
    assert coordinator.choose_action(snapshot, tmp_path, tmp_path, AUTH, paid_possible=False) is None


def test_existing_paid_final_runs_even_when_no_new_spend_is_available(tmp_path):
    name = "agent-formal-H1-157-r0-submit"
    snapshot = _snapshot([name, "a1-adaptive-157-r0-plan"])
    saved = tmp_path / "jobs" / name
    once(saved / "reservation.json", {"job_id": name, "request_sha256": "a" * 64})
    paid = saved / "provider_reply.json"
    once(paid, {"job_id": name, "request_sha256": "a" * 64, "key_slot": "key_01",
                "wire_mode": "responses_stream", "status": "completed", "model": "gpt-6.2-astra",
                "response_id": "fixture", "model_identity": {"reported_reasoning_effort": "xhigh"}})
    action = coordinator.choose_action(snapshot, tmp_path, tmp_path, AUTH, paid_possible=False)
    assert (action.kind, action.job_id) == ("sync", name)
    snapshot["jobs"][name].update(reply="completed", reply_sha256=file_digest(paid))
    action = coordinator.choose_action(snapshot, tmp_path, tmp_path, AUTH, paid_possible=False)
    assert (action.kind, action.job_id) == ("worker", name)


def test_exact_reserved_stage_is_recovered_or_waits_before_any_other_send(tmp_path):
    name = "agent-formal-P1-157-r0-plan-repair"
    snapshot = _snapshot([name, "agent-formal-H1-157-r0-plan"])
    saved = tmp_path / "jobs" / name
    once(saved / "reservation.json", {"job_id": name, "request_sha256": "a" * 64})
    assert coordinator.choose_action(snapshot, tmp_path, tmp_path, AUTH, paid_possible=True) is None
    for leaf in ("raw_provider_response.json", "raw_provider_receipt.json"):
        once(saved / leaf, {"fixture": True})
    action = coordinator.choose_action(snapshot, tmp_path, tmp_path, AUTH, paid_possible=True)
    assert (action.kind, action.job_id) == ("sync", name)
    once(tmp_path / name / "request.json", {"different": "bytes"})
    with pytest.raises(ValueError, match="local recovery bytes"):
        coordinator.choose_action(snapshot, tmp_path, tmp_path, AUTH, paid_possible=True)


def test_isolated_timeout_keeps_same_cell_closed_while_independent_arm_can_dispatch(tmp_path):
    _stop(tmp_path)
    h1 = "agent-formal-H1-157-r0-plan"
    snapshot = _snapshot([JOB, h1])
    failed = tmp_path / "jobs" / JOB / "provider_reply.json"
    snapshot["jobs"][JOB].update(reply="stopped", reply_sha256=file_digest(failed))
    assert coordinator.choose_action(snapshot, tmp_path, tmp_path, AUTH, paid_possible=True) is None
    isolate_timeout(tmp_path, JOB, lookup_status=404, available_units=Decimal("73"), remaining_cap=Decimal("67"))
    action = coordinator.choose_action(snapshot, tmp_path, tmp_path, AUTH, paid_possible=True)
    assert (action.kind, action.job_id) == ("sync", h1)


def test_inspect_selects_current_device_parity_and_requires_actual_transition(tmp_path):
    (tmp_path / "outbox").mkdir()
    parity = {"status": "PASS", "gpu_uuid": "GPU-old", "seeds": list(SEEDS), "passed_seeds": list(SEEDS),
              "test_truth_access_count": 0}
    once(tmp_path / "hardware" / "hardware_parity.json", parity)
    new_path = tmp_path / "hardware" / GPU / "hardware_parity.json"
    once(new_path, {**parity, "gpu_uuid": GPU})
    assert coordinator.inspect_experiment(tmp_path)["gpu_uuid"] == "GPU-old"
    assert coordinator.inspect_experiment(tmp_path, gpu_uuid=GPU)["hardware_parity_sha256"] == file_digest(new_path)
    with pytest.raises(ValueError, match="different EIT GPU"):
        coordinator.inspect_experiment(tmp_path, gpu_uuid="GPU-wrong", parity_path=new_path)

    base = tmp_path / "trajectories" / "H1-157"
    before, fitted = base / "round_00", base / "round_01"
    identity = {"seed": 157, "method": "H1", "round": 0, "test_truth_access_count": 0}
    selection = before / "selection_receipt.json"
    once(selection, {**identity, "outgoing_ids": [f"candidate-{n}" for n in range(32)]})
    once(before / "reveal_receipt.json", {
        **identity, "selection_receipt_sha256": file_digest(selection),
        "label_access": {"requested_rows": 32, "purpose": "after_acquisition_fit",
                         "roles": "u0", "acquisitions_frozen": True},
    })
    once(fitted / "fit_receipt.json", {**identity, "round": 1, "active_labels": 365,
                                      "fit": {"checkpoint_sha256": "b" * 64},
                                      "validation": {"all_outputs_finite": True}})
    assert coordinator.inspect_experiment(tmp_path, gpu_uuid=GPU)["completed"]["H1-157"] == 0
    for name in ("observed_feedback.json", "llm_state.json", "memory.json"):
        once(fitted / name, {"fixture": True})
    assert coordinator.inspect_experiment(tmp_path, gpu_uuid=GPU)["completed"]["H1-157"] == 1
    selection.write_bytes(selection.read_bytes() + b" ")
    with pytest.raises(ValueError, match="B32"):
        coordinator.inspect_experiment(tmp_path, gpu_uuid=GPU)
