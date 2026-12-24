from pathlib import Path
import json

import pytest

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import SEEDS, load_historical

from studies.astra import llm_protocol as llm

ROOT = Path(__file__).resolve().parents[2]
SCALES = {"V1": 6.503, "V2": 13.1585}


def test_bundled_history_includes_every_seed_and_binds_first_feedback():
    for seed in SEEDS:
        state = load_historical(ROOT, seed, 1)
        assert len(state.history) == 1
        assert len(state.history[0]["records"]) == 32
        assert len(state.provenance["expected_observed"]) == 365
        assert len(state.provenance["expected_candidates"]) == 2965
    with pytest.raises(ValueError, match="--revision"):
        load_historical(ROOT, SEEDS[0], 2)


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


def test_fit_loads_round_zero_graphs_before_opening_labels(monkeypatch, tmp_path):
    from src.qgeognn_al.active_learning_v2 import protocol
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3 import trajectory

    class StopBeforeLabels(Exception):
        pass

    def stop(*args):
        raise StopBeforeLabels

    state = load_historical(ROOT, 157, 0)
    batch = sorted(state.provenance["expected_candidates"])[:32]
    monkeypatch.setattr(protocol, "RestrictedLabelStore", stop)
    with pytest.raises(StopBeforeLabels):
        trajectory._fit(ROOT, 157, tmp_path, state, None, {"batch_ids": batch},
                        device="cpu", fit_dir=tmp_path, feedback_file=tmp_path / "feedback.json")
