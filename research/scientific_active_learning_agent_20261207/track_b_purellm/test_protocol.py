"""Run offline against a real frozen A7 catalog and simulated gateway receipts."""

import json

import pytest

from research.llm_numerical_overnight_20261205.test_llm_protocol import first, proposal  # noqa: F401

from research.llm_numerical_overnight_20261205.test_llm_protocol import ROOT, SCALES
from research.scientific_active_learning_agent_20261207.track_b_purellm import feedback_variants, protocol, runner
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import load_historical


DRAFT = {"bottleneck": "Uncertain coverage at matched loads.", "feedback_review": "NO_PRIOR_BATCH",
         "observed_evidence_ids": [], "competing_explanations": ["Chemistry and preparation can both shift V2."],
         "allocation": [{"purpose": "Probe matched settings across molecules.", "slots": 32}],
         "stop_or_defer": "Defer non-informative repeats."}
ROUTE = {"wire_mode": "responses_stream", "key_slot": 1}


def answer(path, text):
    runner.once(path.with_name("provider_reply.json"), {
        **ROUTE, "job_id": path.parent.name, "request_sha256": runner.sha(path), "status": "completed",
        "model": "gpt-6.2-astra", "response_id": path.parent.name,
        "model_identity": {"reported_reasoning_effort": "xhigh"}, "text": json.dumps(text),
    })


def test_two_calls_use_frozen_a7_candidates_and_real_validator(tmp_path, first):
    p1 = protocol.planning_stage(first)
    h1 = protocol.planning_stage(first, method="H1", quantitative_state={"status": "unavailable"})
    assert p1.messages[1] == first.messages[1]
    h1_wire = json.loads(h1.messages[1]["content"])
    assert h1_wire.pop("quantitative_learning_state") == {"status": "unavailable"}
    assert h1_wire == json.loads(p1.messages[1]["content"])
    assert p1.binding["mapping_sha256"] == first.binding["mapping_sha256"] == h1.binding["mapping_sha256"]
    assert (h1_wire["candidate_count"], h1_wire["observed_count"]) == (2997, 333)
    assert "V1_ml" not in h1_wire["table_columns"]["candidates"]
    assert "V2_ml" not in h1_wire["table_columns"]["candidates"]
    with pytest.raises(ValueError, match="total 32"):
        protocol.assess_plan(p1, {**DRAFT, "allocation": [{"purpose": "one", "slots": 31}]})
    with pytest.raises(ValueError, match="visible O"):
        protocol.assess_plan(p1, {**DRAFT, "observed_evidence_ids": ["O-9999999"]})

    assert runner.stage_calls(tmp_path, first, ROUTE)[-1] == "PLAN_WAITING_FOR_REPLY"
    base = tmp_path / "outbox"
    plan_path = base / "agent-formal-P1-157-r0-plan" / "request.json"
    answer(plan_path, DRAFT)
    assert runner.stage_calls(tmp_path, first, ROUTE)[-1] == "SUBMIT_WAITING_FOR_REPLY"
    submit = base / "agent-formal-P1-157-r0-submit" / "request.json"
    frozen = runner.read(submit)
    assert frozen["binding"]["planning_reply_sha256"] == runner.sha(plan_path.with_name("provider_reply.json"))
    assert frozen["messages"][1] == first.messages[1]
    answer(submit, proposal(first))
    stage, decision, receipt, status = runner.stage_calls(tmp_path, first, ROUTE)
    assert status is None
    assert decision.valid and len(decision.canonical_ids) == 32
    assert receipt["provider_reply_sha256"] == runner.sha(submit.with_name("provider_reply.json"))
    assert runner.source.llm.memory_after_final(stage, decision, decision.canonical_ids)["rounds"]["0"]["selected"]


def test_one_planning_repair_is_bound_and_resumable(tmp_path, first):
    runner.stage_calls(tmp_path, first, ROUTE, stage_only=True)
    base = tmp_path / "outbox"
    first_path = base / "agent-formal-P1-157-r0-plan" / "request.json"
    answer(first_path, {**DRAFT, "feedback_review": "No feedback."})
    assert runner.stage_calls(tmp_path, first, ROUTE)[-1] == "PLAN_WAITING_FOR_REPLY"
    repair = base / "agent-formal-P1-157-r0-plan-repair" / "request.json"
    repair_job, initial = runner.read(repair), runner.read(first_path)
    assert repair_job["attempt"] == 1
    assert repair_job["binding"] == initial["binding"] and repair_job["messages"][:2] == initial["messages"]
    answer(repair, DRAFT)
    assert runner.stage_calls(tmp_path, first, ROUTE)[-1] == "SUBMIT_WAITING_FOR_REPLY"


def test_feedback_ablation_keeps_actual_observed_and_candidate_tables(first):
    later = load_historical(ROOT, 157, 1)
    final_ids = [record["candidate_id"] for record in later.history[0]["records"]]
    initial = runner.source.llm.assess_proposal(first, proposal(first))
    memory = runner.source.llm.memory_after_final(first, initial, final_ids)
    stage = runner.source.llm.stage_proposal(ROOT, later, endpoint_scales=SCALES, snapshot=memory)
    regions = feedback_variants.observed_region_feedback(stage)
    assert sum(region["observed_n"] for region in regions.values()) == 32
    control = feedback_variants.offline_variant(stage, "no_history_explanation")
    matched = feedback_variants.offline_variant(stage, "factual_matched_summary")
    real = feedback_variants.offline_variant(stage, "actual_regions", regions=regions)
    shuffled = feedback_variants.offline_variant(stage, "shuffled_regions", regions=regions, permutation_seed=157)
    assert control.binding["feedback_word_count"] == 0
    assert matched.binding["feedback_word_count"] == 1
    assert real.binding["offline_only"] and shuffled.binding["offline_only"]
    real_packet, shuffled_packet = [json.loads(item.messages[1]["content"]) for item in (real, shuffled)]
    actual = real_packet.pop("offline_regional_diagnostic")["regions"]
    permuted = shuffled_packet.pop("offline_regional_diagnostic")["regions"]
    assert real_packet == shuffled_packet == json.loads(stage.messages[1]["content"])
    assert sorted(map(str, actual.values())) == sorted(map(str, permuted.values()))
    assert all(permuted[key] != actual[key] for key in actual)
