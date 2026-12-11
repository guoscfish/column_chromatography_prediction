import json
from dataclasses import replace

import pytest

from research.lmabo_adaptive_acquisition_20261209.controller import (
    BASELINES, LLM, DecisionLedger, RetryableTransportError, UnresolvedTransportError,
    baseline_decision, validate_response,
)
from research.lmabo_adaptive_acquisition_20261209.light_state import (
    BATCH, L0, Binding, GeometrySummary, Prediction, PriorBatch, PublicRow, ScienceSummary,
    TransitionQualification, build_light_state, digest,
)


def fixture_inputs(history=("S", "S", "S"), checkpoint="fit", *, seed=157, science=False):
    initial = [f"initial-{i}" for i in range(L0)]
    available = [f"pool-{i}" for i in range(10 * BATCH)]
    offset = len(history) * BATCH
    labeled, pool = initial + available[:offset], available[offset:]
    roles = {**dict.fromkeys(initial, "l0"), **dict.fromkeys(available, "u0"),
             "dev": "validation", "sealed": "test"}
    rows = {row: PublicRow(f"molecule-{i % 20}", (0.1, 1.0, 2.0, "EA", 0.5))
            for i, row in enumerate(initial + available)}
    predictions = dict.fromkeys(pool, Prediction((2.0, 1.0), (1.0, 0.5), (3.0, 2.0)))
    binding = Binding(seed, len(labeled), digest(checkpoint), digest(labeled), digest(pool),
                      digest("training"), digest("gpu-env"), digest(roles), (1.0, 2.0))
    batches = []
    for i, choice in enumerate(history[-3:], start=max(0, len(history) - 3)):
        ids = available[i * BATCH:(i + 1) * BATCH]
        batches.append(PriorBatch(L0 + (i + 1) * BATCH, choice, digest(f"pre-fit-{i}"),
                                  digest(f"selection-{i}"), digest(f"revealed-{i}"),
                                  dict.fromkeys(ids, (2.0, 1.0)), dict.fromkeys(ids, (0.9, 2.0))))
    science_counts = ScienceSummary(binding, digest("science"), 2, 1, 1, (3, 0, 0), (2, 0, 0),
                                    ((0.5, 0.6), None, None)) if science else None
    return dict(binding=binding, labeled_ids=labeled, pool_ids=pool, roles=roles, public_rows=rows,
                predictions=predictions, strategy_history=history, prior_batches=batches, science=science_counts,
                planned_budget=L0 + len(available))


def reply(strategy="S"):
    return {"selected_strategy": strategy, "state_evidence": [
        {"feature": "budget.current", "value": 429, "interpretation": "Learning is in the early stages."}],
        "expected_advantage": "Gather actionable responses to plausible mechanisms.",
        "risk": "Selected-row residuals provide biased feedback.",
        "reconsideration_condition": "Review newly measured directional evidence."}


class MockTransport:
    def __init__(self, *responses, recovered=None):
        self.responses = iter(responses)
        self.recovered = recovered
        self.sent = []
        self.lookups = []

    def send(self, request, key):
        self.sent.append((request, key))
        item = next(self.responses)
        if isinstance(item, Exception):
            raise item
        return item

    def recover(self, request, key):
        self.lookups.append((request, key))
        return self.recovered


def test_compact_state_uses_frozen_scales_and_selected_row_feedback():
    state = build_light_state(**fixture_inputs(science=True))
    features = state.features
    assert features["budget"] == {"current": 429, "target": 653, "remaining_rounds": 7, "batch_size": 32}
    assert features["model"]["endpoint"]["V2"]["predicted_span_over_l333_scale"]["median"] == 0.75
    assert features["feedback"]["recent"][-1]["endpoints"]["V2"]["median_signed"] == -0.5
    assert features["feedback"]["recent"][-1]["endpoints"]["V1"]["high_pre_query_prediction"]["count"] == 32
    for withheld in ("pool-", "molecule-", "sealed", "dev", "checkpoint_sha256"):
        assert withheld not in state.features_json


def test_public_metadata_pool_predictions_and_reveals_are_role_bounded():
    data = fixture_inputs()
    data["public_rows"]["sealed"] = PublicRow("forbidden", (0, 1, 2, "EA", 1))
    with pytest.raises(ValueError, match="unauthorized role"):
        build_light_state(**data)
    data = fixture_inputs()
    data["predictions"]["dev"] = Prediction((9, 9))
    with pytest.raises(ValueError, match="current U"):
        build_light_state(**data)
    data = fixture_inputs()
    data["prior_batches"][-1].measured["sealed"] = (9999, 9999)
    with pytest.raises(ValueError, match="revealed ordered-L suffix"):
        build_light_state(**data)
    data = fixture_inputs()
    data["prior_batches"][-1].measured.pop(data["labeled_ids"][-1])
    with pytest.raises(ValueError, match="revealed ordered-L suffix"):
        build_light_state(**data)


def test_budget_partition_and_geometry_drift_are_detected():
    data = fixture_inputs()
    with pytest.raises(ValueError, match="complete B32"):
        build_light_state(**(data | {"planned_budget": 494}))
    with pytest.raises(ValueError, match="ordered support"):
        build_light_state(**(data | {"pool_ids": data["pool_ids"][::-1]}))
    with pytest.raises(ValueError, match="complete frozen partition"):
        build_light_state(**data, experiment_lane="prospective")
    foreign = replace(data["binding"], checkpoint_sha256=digest("foreign"))
    with pytest.raises(ValueError, match="another checkpoint"):
        build_light_state(**data, geometry=GeometrySummary(foreign, digest("summary")))
    with pytest.raises(ValueError, match="bank hash"):
        build_light_state(**data, geometry=GeometrySummary(data["binding"], digest("summary"), gradient_norm_median=1))


@pytest.mark.parametrize("change", [
    {"selected_strategy": "IVR"}, {"candidate_ids": ["C-0021"]}, {"risk": "Try row C-0179"},
    {"state_evidence": [{"feature": "validation.rmse", "value": 1, "interpretation": "Undisclosed."}]},
    {"state_evidence": [{"feature": "budget.current", "value": 428, "interpretation": "Incorrect."}]},
    {"state_evidence": [{"feature": "policy_history.scientific_eligible", "value": 1, "interpretation": "Wrong."}]},
])
def test_response_rejects_unsupported_strategies_facts_and_row_ids(change):
    state = build_light_state(**fixture_inputs())
    assert validate_response(json.dumps(reply()), state) == reply()
    with pytest.raises(ValueError):
        validate_response(json.dumps(reply() | change), state)
    with pytest.raises(ValueError, match="duplicate"):
        validate_response('{"selected_strategy":"S","selected_strategy":"N"}', state)


def test_feedback_bases_s_on_persistent_residual_and_actual_strict_pairs():
    state = build_light_state(**fixture_inputs(science=True))
    assert baseline_decision("Feedback-Policy", state)["selected_strategy"] == "S"
    state = build_light_state(**fixture_inputs())
    assert baseline_decision("Feedback-Policy", state)["selected_strategy"] == "N"
    assert baseline_decision("Fixed-Switch", state)["selected_strategy"] == "S"
    assert baseline_decision("Budget-Policy", state)["selected_strategy"] == "N"
    assert baseline_decision("Random-Policy", state) == baseline_decision("Random-Policy", state)


def test_unqualified_switch_is_ineligible_and_adaptivity_does_not_call_llm(tmp_path):
    data = fixture_inputs(("S", "N", "N"))
    state = build_light_state(**data)
    assert baseline_decision("Fixed-Scientific", state)["status"] == "INELIGIBLE"
    with pytest.raises(ValueError, match="ineligible"):
        validate_response(json.dumps(reply()), state)
    ledger = DecisionLedger(tmp_path)
    ledger.freeze_baselines(state)
    assert ledger.freeze_llm(state, None)["result"]["status"] == "ELIGIBILITY_FALLBACK"
    with pytest.raises(RuntimeError, match="two-arm comparison"):
        ledger.require_frozen_panel(state)
    foreign = replace(data["binding"], ordered_l_sha256=digest("other"))
    with pytest.raises(ValueError, match="another state"):
        build_light_state(**data, scientific_qualification=TransitionQualification(foreign, digest("cert")))
    qualified = build_light_state(**data, scientific_qualification=TransitionQualification(data["binding"], digest("mock cert")))
    assert validate_response(json.dumps(reply()), qualified)["selected_strategy"] == "S"


def test_freeze_precedes_outcomes_and_recovery_is_idempotent(tmp_path):
    state = build_light_state(**fixture_inputs())
    ledger = DecisionLedger(tmp_path)
    def reader(binding, decisions):
        assert binding == state.binding
        return set(decisions)

    with pytest.raises(RuntimeError, match="frozen first"):
        ledger.read_outcomes(state, reader)
    ledger.freeze_baselines(state)
    with pytest.raises(RuntimeError, match="LLM-Policy"):
        ledger.read_outcomes(state, reader)
    transport = MockTransport(RetryableTransportError(), json.dumps(reply()))
    published = ledger.freeze_llm(state, transport)
    assert len(transport.sent) == 2
    assert transport.sent[0][0] == transport.sent[1][0]
    assert transport.sent[0][1] != transport.sent[1][1]
    assert ledger.read_outcomes(state, reader) == {*BASELINES, LLM}
    assert ledger.freeze_llm(state, None) == published
    assert [item["status"] for item in published["result"]["attempts"]] == ["RETRYABLE_TRANSPORT", "ACCEPTED"]
    with pytest.raises(RuntimeError, match="artifact drift"):
        ledger.freeze_baselines(build_light_state(**fixture_inputs(science=True)))
    with pytest.raises(RuntimeError, match="frozen first"):
        ledger.read_outcomes(build_light_state(**fixture_inputs(checkpoint="other branch")), reader)


def test_interrupted_llm_request_recovers_by_attempt_key_without_resend(tmp_path):
    ledger = DecisionLedger(tmp_path)
    state = build_light_state(**fixture_inputs())
    transport = MockTransport(UnresolvedTransportError(), recovered=json.dumps(reply()))
    with pytest.raises(UnresolvedTransportError):
        ledger.freeze_llm(state, transport)
    result = ledger.freeze_llm(state, transport)["result"]
    assert len(transport.sent) == 1 and transport.lookups == transport.sent
    assert result["attempts"][0]["recovered"]


@pytest.mark.parametrize("responses, status", [
    (("invalid JSON",), "INVALID_RESPONSE"),
    ((RetryableTransportError(), RetryableTransportError()), "RETRYABLE_TRANSPORT"),
])
def test_exhaustion_uses_labeled_engineering_fallback(tmp_path, responses, status):
    ledger = DecisionLedger(tmp_path)
    transport = MockTransport(*responses)
    result = ledger.freeze_llm(build_light_state(**fixture_inputs()), transport)["result"]
    assert (result["selected_strategy"], result["status"], result["reason"]) == ("N", "ENGINEERING_FALLBACK", status)
    assert len(transport.sent) == len(responses)
