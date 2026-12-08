"""Offline tests of the adaptive acquisition boundary and deterministic resume."""

from copy import deepcopy
from types import SimpleNamespace

import pandas as pd
import numpy as np
import pytest

from research.scientific_active_learning_agent_20261207.track_c_quantitative_feedback.state import build_learning_state
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.memory_manager import MemoryManager
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, dumps, file_digest, once, read

from research.scientific_active_learning_agent_20261207.track_d_agent.agent import (
    PLAN_PROMPT, assess_final, assess_plan, prepare_decision,
)
from research.scientific_active_learning_agent_20261207.track_d_agent.tools import Toolset
from research.scientific_active_learning_agent_20261207.track_d_agent.run import RoundNumerics
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.identity_codec import IdentityCodec

CHECKPOINT = "a" * 64
ROUTE = {"key_slot": "recorded_test_slot", "wire_mode": "responses_stream"}


def test_round_numerics_uses_visible_aliases_in_checkpoint_order():
    codec = IdentityCodec.from_pool({"anchor": "CO", "left": "C", "right": "CC"})
    observed = codec.row("anchor", observed=True)
    left, right = (codec.row(row, observed=False) for row in ("left", "right"))
    stage = SimpleNamespace(context=SimpleNamespace(all_row_ids=codec.all_row_ids,
        observed={observed: {}}, candidates={left: {}, right: {}}))
    trajectory = SimpleNamespace(context=SimpleNamespace(ids=list), labeled=["anchor"], pool=["right", "left"])
    numerics = RoundNumerics(trajectory, stage, {})
    assert numerics.observed == [observed]
    assert numerics.candidates == [right, left]
    distances = np.array([[0, 4, 6], [4, 0, 2], [6, 2, 0]], dtype=float)
    numerics.__dict__["distances"] = SimpleNamespace(chemical_distances=distances, latent_distances=distances)
    assert numerics.coverage([left])["latent"]["with_proposal_mean"] == 1


def _row(identity, number, *, observed=False):
    result = {"id": identity, "smiles": "CO", "molecule_id": "M-001",
              "conditions": {"CAS": "test", "column_specs": "test", "purity_raw": "99%", "density": "1",
                             "sample_volume": str(10 + number), "loading_solvent": "EA",
                             "loading_solvent_volume": "20", "PE/EA": "5/1", "flow": "1"}}
    if observed:
        result.update(V1_ml=5.0, V2_ml=7.0, record_kind="initial_L333")
    else:
        result.update(pred_V1_q50_ml=5.0 + number / 5, pred_V2_q50_ml=7.0 + number / 5)
    return result


@pytest.fixture
def round_state():
    candidates = {f"C-{i:04d}": _row(f"C-{i:04d}", i) for i in range(1, 41)}
    observed = {"O-0001": _row("O-0001", 0, observed=True),
                "O-0002": _row("O-0002", 1, observed=True)}
    context = SimpleNamespace(seed=157, round=0, checkpoint=CHECKPOINT, candidates=candidates,
                              observed=observed, all_row_ids={key: digest(key)[:20]
                                                             for key in candidates.keys() | observed.keys()})
    memory = MemoryManager(157)
    packet = {"memory": {"latest_feedback": []}, "candidate_count": len(candidates),
              "candidates": list(candidates.values()), "observed": list(observed.values()),
              "initial_L333_scales_ml": {"V1": 1.0, "V2": 2.0}}
    stage = SimpleNamespace(context=context, memory=memory, packet=packet,
                            binding={"checkpoint_sha256": CHECKPOINT, "wire_packet_sha256": digest(packet)},
                            messages=[{"role": "system", "content": PLAN_PROMPT},
                                      {"role": "user", "content": dumps(packet)}])
    learning = build_learning_state(candidates.values(), observed.values(), [], {"V1": 1.0, "V2": 2.0},
                                    checkpoint=CHECKPOINT)
    return stage, learning


def _plan(calls=()):
    return {"bottleneck": "Weak loading-volume response", "competing_explanations": ["Compressed slope", "Sparse conditions"],
            "scientific_question": "Does the slope transfer?", "information_gap": "Limited observed pairs",
            "preliminary_design": "Acquire volume spans.", "tool_calls": list(calls)}


def _call(name, args=None):
    return {"tool_name": name, "arguments": args or {}, "purpose": "Check support for the response slope."}


def _response(diagnostics, number=32):
    ids = [f"C-{i:04d}" for i in range(1, number + 1)]
    return {"candidate_ids": ids, "batch_reason": "Resolve response over different sample volumes.",
            "notes": [{"candidate_id": row, "purpose": f"Improve support at volume {i + 11} µL.",
                       "evidence": [], "hypothesis_id": None} for i, row in enumerate(ids)],
            "feedback_interpretation": "NO_PRIOR_BATCH", "hypothesis_updates": [],
            "batch_review": "The lowest and highest levels anchor the response envelope.",
            "evidence_review": [{"receipt_id": row["receipt_id"], "disposition": "qualify",
                                 "reason": "These observations reflect acquired support."} for row in diagnostics]}


def _reply(outbox, phase, content=None, *, status="completed", job_suffix="", **options):
    path = outbox / f"a1-adaptive-157-r0-{phase}{job_suffix}" / "request.json"
    reply = {**ROUTE, "job_id": path.parent.name, "request_sha256": file_digest(path), "status": status,
             "model": "gpt-6.2-astra", "response_id": "mock-provider-id" if status == "completed" else None,
             "text": dumps(content) if content is not None else None, **options}
    once(path.with_name("provider_reply.json"), reply)


def test_mock_oracle_resumes_and_reveals_only_validated_batch(round_state, tmp_path):
    stage, learning = round_state
    tools = Toolset(stage.context, learning, {})
    state, outbox = tmp_path / "round_00", tmp_path / "outbox"
    source = tmp_path / "synthetic.csv"
    truth = [(digest(row)[:20], "u0") for row in stage.context.candidates] + [("sealed", "test")]
    pd.DataFrame([{"sample_id": key, "V1_ml": 123.0, "V2_ml": 456.0} for key, _ in truth]).to_csv(source, index=False)
    oracle = RestrictedLabelStore(source, pd.DataFrame(truth, columns=["sample_id", "role"]))
    assert prepare_decision(state, outbox, stage, tools, ROUTE)[2] == "WAITING_FOR_PROVIDER"
    assert oracle.audit == []
    _reply(outbox, "plan", _plan([_call("search_candidate_region", {"limit": 2})]))
    assert prepare_decision(state, outbox, stage, tools, ROUTE)[2] == "WAITING_FOR_PROVIDER"
    diagnostics = read(state / "tool_receipts.json")["receipts"]
    assert len(diagnostics) == 2 and diagnostics[1]["support_count"] == 40
    assert "123.0" not in (outbox / "a1-adaptive-157-r0-final" / "request.json").read_text()
    _reply(outbox, "final", _response(diagnostics))
    decision, report, status = prepare_decision(state, outbox, stage, tools, ROUTE)
    assert status == "BATCH_VALIDATED"
    assert report["tool_units"] == 1
    assert prepare_decision(state, outbox, stage, tools, ROUTE)[1] == report
    assert not oracle.audit
    oracle.freeze_acquisitions(decision.canonical_ids)
    assert list(oracle.reveal(decision.canonical_ids, "after_acquisition_fit").shape) == [32, 2]
    with pytest.raises(PermissionError):
        oracle.reveal([stage.context.all_row_ids["C-0040"]], "after_acquisition_fit")
    with pytest.raises(PermissionError):
        oracle.reveal(["sealed"], "after_acquisition_fit")
    changed_context = deepcopy(stage.context)
    changed_context.checkpoint = "b" * 64
    with pytest.raises(ValueError, match="current checkpoint"):
        Toolset(changed_context, learning, {})
    changed_learning = build_learning_state(changed_context.candidates.values(), changed_context.observed.values(),
                                            [], {"V1": 1.0, "V2": 2.0}, checkpoint=changed_context.checkpoint)
    changed = Toolset(changed_context, changed_learning, {})
    with pytest.raises(ValueError, match="immutable receipt differs"):
        prepare_decision(state, outbox, stage, changed, ROUTE)


@pytest.mark.parametrize("modification,error", [
    ({"candidate_ids": ["T-001"] * 32}, "evidence citations"),
    ({"candidate_ids": ["C-9999"] * 32}, "outside current L/U"),
    ({"candidate_ids": ["C-0001"] * 32}, "duplicate"),
    ({"candidate_ids": ["C-0001"]}, "choice_count"),
    ({"evidence_review": [{"receipt_id": "T-0000", "disposition": "trust", "reason": "fabricated"}]}, "evidence citations"),
])
def test_invalid_scientific_batches(round_state, modification, error):
    stage, learning = round_state
    tools = Toolset(stage.context, learning, {})
    receipts = [tools.execute("inspect_learning_state", {})]
    reply = {**_response(receipts), **modification}
    with pytest.raises(ValueError, match=error):
        assess_final(reply, stage, tools, receipts)


def test_strict_contrasts_dependency_and_response_source(round_state):
    stage, learning = round_state
    tools = Toolset(stage.context, learning, {}, observed_predictions=lambda: {
        "O-0001": {"V1": 4.0, "V2": 6.0}, "O-0002": {"V1": 5.0, "V2": 7.0},
    })
    facts = tools.execute("analyze_model_response", {"ids": ["C-0001"], "axis": "sample_volume"})
    assert all("observed_delta_ml" not in row for row in facts["result"]["pairs"])
    assert all(row["axis"] == "sample_volume" for row in facts["result"]["pairs"])
    actual = tools.execute("analyze_model_response", {"ids": ["O-0001"], "limit": 1})
    pair = actual["result"]["pairs"][0]
    assert pair["observed_delta_ml"] == {"V1": 0.0, "V2": 0.0}
    assert pair["current_q50_delta_ml"] == {"V1": 1.0, "V2": 1.0}
    response = _response([facts])
    response["notes"][0]["evidence"] = [{"id": "C-0033", "use": "single_factor"}]
    with pytest.raises(ValueError, match="require.*peers"):
        assess_final(response, stage, tools, [facts])
    response["notes"][0]["evidence"] = [{"id": "O-0001", "use": "replicate"}]
    with pytest.raises(ValueError, match="unsupported_evidence_use"):
        assess_final(response, stage, tools, [facts])


def test_tool_cost_and_unavailable_training_method(round_state):
    stage, learning = round_state
    tools = Toolset(stage.context, learning, {})
    assert assess_plan(_plan(), tools)["tool_calls"] == []
    expensive = [_call("compute_gradient_ivr"), _call("compute_training_aware_acquisition")]
    with pytest.raises(ValueError, match="10 of 8"):
        assess_plan(_plan(expensive), tools)
    with pytest.raises(ValueError, match="at most 4"):
        assess_plan(_plan([_call("analyze_coverage")] * 5), tools)
    with pytest.raises(ValueError, match="candidate aliases"):
        assess_plan(_plan([_call("compute_gradient_ivr", {"ids": ["O-0001"]})]), tools)
    unavailable = tools.execute("compute_training_aware_acquisition", {})
    assert unavailable["reliability_status"] == unavailable["evidence_kind"] == "unavailable"
    public = deepcopy(stage.context)
    public.candidates["C-0001"]["V1_ml"] = 99.0
    with pytest.raises(ValueError, match="observed-data fields"):
        Toolset(public, learning, {})


def test_audited_retry_and_correction(round_state, tmp_path):
    stage, learning = round_state
    tools = Toolset(stage.context, learning, {})
    state, outbox = tmp_path / "round", tmp_path / "outbox"
    prepare_decision(state, outbox, stage, tools, ROUTE)
    _reply(outbox, "plan", status="network_error_before_send", retry_safe=True)
    assert prepare_decision(state, outbox, stage, tools, ROUTE)[2] == "WAITING_FOR_TRANSPORT_RETRY"
    _reply(outbox, "plan", _plan(), job_suffix="-retry")
    prepare_decision(state, outbox, stage, tools, ROUTE)
    diagnostics = read(state / "tool_receipts.json")["receipts"]
    _reply(outbox, "final", _response(diagnostics, number=31))
    assert prepare_decision(state, outbox, stage, tools, ROUTE)[2] == "WAITING_FOR_PROVIDER"
    original = outbox / "a1-adaptive-157-r0-final" / "validation_failure.json"
    assert "original_response" in read(original)
    _reply(outbox, "final", _response(diagnostics), job_suffix="-repair")
    assert prepare_decision(state, outbox, stage, tools, ROUTE)[2] == "BATCH_VALIDATED"


def test_alternate_a100_only_advances_with_shared_p0_parity(tmp_path, monkeypatch):
    from pathlib import Path

    from research.scientific_active_learning_agent_20261207.track_d_agent import run
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import file_digest

    source = tmp_path / "old"
    route = source / "qualification_release.json"
    training = {"source": "fixed"}
    packages = {"torch": "qualified"}
    archives = {name: file_digest(Path(run.task_d.__file__).with_name(name)) for name in
                ("llm_protocol.py", "SCIENTIFIC_PROMPT.md", "fusion.py", "task_d.py")}
    once(route, {"status": "PASS", "model": "gpt-6.2-astra", "key_slot": "key_01",
                 "wire_mode": "responses_stream", "code": archives})
    once(source / "contract.json", {"qualification_sha256": file_digest(route), "code": archives,
                                    "test_truth_access_count": 0, "seeds": list(run.SEEDS),
                                    "training_source": training, "packages": packages, "gpu_uuid": "GPU-p0"})
    stage_a = tmp_path / "stage_a"
    once(stage_a / "queue_contract.json", {"archive": True})
    monkeypatch.setattr(run.task_d.seq, "code_hashes", lambda: training)
    monkeypatch.setattr(run.task_d.v3, "verify_frozen_config", lambda record: None)
    output = tmp_path / "a1"
    args = SimpleNamespace(source=source, stage_a=stage_a, output=output, mode="stage", hardware_parity=None)
    run._comparison_contract(args, packages, "GPU-new")
    assert not (output / "hardware_admission.json").exists()
    args.mode = "advance"
    with pytest.raises(RuntimeError, match="five-seed L365"):
        run._comparison_contract(args, packages, "GPU-new")
    args.hardware_parity = tmp_path / "hardware" / "hardware_parity.json"
    receipts = {}
    for seed in run.SEEDS:
        path = args.hardware_parity.parent / f"seed_{seed}" / "seed_parity.json"
        once(path, {"seed_pass": True})
        receipts[str(seed)] = file_digest(path)
    once(args.hardware_parity, {"status": "PASS", "reference_gpu_uuid": "GPU-p0", "gpu_uuid": "GPU-new",
                                "seeds": list(run.SEEDS), "passed_seeds": list(run.SEEDS),
                                "source_contract_sha256": file_digest(source / "contract.json"),
                                "training_source": training, "test_truth_access_count": 0,
                                "per_seed_receipts_sha256": receipts})
    run._comparison_contract(args, packages, "GPU-new")
    admitted = read(output / "hardware_admission.json")
    assert admitted["basis"] == "five_seed_P0_L365_replay"
    assert admitted["hardware_parity_sha256"] == file_digest(args.hardware_parity)
