"""Offline replay and switch qualification. All new fit and reveal receipts are mocks."""
from copy import deepcopy
import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from research.llm_numerical_overnight_20261205 import gateway_dispatch, llm_protocol
from research.llm_numerical_overnight_20261205.test_llm_protocol import proposal
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.frozen_state import load_historical
from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import digest, file_digest, once, read

from research.lmabo_adaptive_acquisition_20261209 import scientific_switch as adapter

ROOT = Path(__file__).resolve().parents[2]
SCALES = {"V1": 6.503, "V2": 13.1585}
QUANTILES = ("V1_q10", "V1_q50", "V1_q90", "V2_q10", "V2_q50", "V2_q90")


@pytest.fixture(scope="module")
def scientific_start():
    return load_historical(ROOT, 157, 0)


def make_fit(directory, state, round_index, labeled, pool, canonical):
    model = directory / "model/best.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(f"mock seed {state.seed} round {round_index} checkpoint".encode())
    for name, ids in (("labeled_indices", labeled), ("unlabeled_indices", pool)):
        np.save(directory / f"{name}.npy", [canonical.tolist().index(key) for key in ids], allow_pickle=False)
    fit = {
        "method": "current_ivr", "seed": state.seed, "round": round_index,
        "active_labels": len(labeled), "test_truth_access_count": 0,
        "labeled_ids_hash": stable_hash(labeled), "pool_ids_hash": stable_hash(pool),
        "fit": {"checkpoint_sha256": file_digest(model), "checkpoint_state_hash": digest(f"state {round_index}"),
                "initialization_seed": state.seed, "initialization_hash": digest("mock fixed init")},
        "files": {name: file_digest(directory / name)
                  for name in ("labeled_indices.npy", "unlabeled_indices.npy", "model/best.pt")},
    }
    once(directory / "fit_receipt.json", fit)
    return fit


def make_numerical_round(tmp_path, state, memory, *, ordered_support=None, quantile_shift=0):
    labeled, pool = ordered_support or (state.provenance["expected_observed"],
                                        state.provenance["expected_candidates"])
    selected = list(reversed(pool[:32]))
    remaining = [key for key in pool if key not in selected]
    canonical = np.array(sorted([*labeled, *pool]), dtype=str)
    origin, destination = tmp_path / "before", tmp_path / "after"
    fit = make_fit(origin, state, state.round, labeled, pool, canonical)
    target = make_fit(destination, state, state.round + 1, [*labeled, *selected], remaining, canonical)
    identity = {key: val for key, val in fit.items() if key not in ("fit", "files")}
    paths = {"bank": origin / "acquisition_artifacts/gradient_bank.npy", "q": origin / "selected_predictions.npy"}
    paths["bank"].parent.mkdir()
    bank = np.lib.format.open_memmap(paths["bank"], mode="w+", dtype=np.float32, shape=(len(canonical), 2, 512))
    bank.flush()
    np.save(paths["q"], np.tile(np.arange(1, 7) + quantile_shift, (32, 1)), allow_pickle=False)
    files = {str(path.relative_to(origin)): file_digest(path) for path in paths.values()}
    selection = {
        **identity, "outgoing_ids": selected, "fit_receipt_sha256": file_digest(origin / "fit_receipt.json"),
        "auxiliary_fits": [], "files": files,
        "acquisition_contract": {
            "method": "current_ivr", "outer_seed": state.seed, "source_round": state.round,
            "source_checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
            "source_checkpoint_state_hash": fit["fit"]["checkpoint_state_hash"],
            "ordered_labeled_ids_hash": fit["labeled_ids_hash"], "ordered_pool_ids_hash": fit["pool_ids_hash"],
            "ordered_reference_ids_hash": fit["pool_ids_hash"], "selected_ids_ordered_hash": stable_hash(selected),
            "files": files,
        },
    }
    selection_path = origin / "selection_receipt.json"
    once(selection_path, selection)
    once(origin / "reveal_receipt.json", {
        **identity, "selection_receipt_sha256": file_digest(selection_path),
        "selected_ids_ordered_hash": stable_hash(selected),
        "label_access": {"roles": "u0", "acquisitions_frozen": True, "purpose": "after_acquisition_fit",
                         "requested_rows": 32, "requested_ids_hash": ids_hash(selected)},
    })
    once(destination / "fit_audit.json", target["fit"])
    candidate_predictions = destination / adapter.CANDIDATE_PREDICTIONS
    with gzip.open(candidate_predictions, "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", *QUANTILES])
        writer.writerows([key, 1, 2, 3, 4, 5, 6] for key in remaining)
    requested = []

    def read_revealed(ids):
        assert list(ids) == selected
        requested.append(ids)
        return [[3 + slot / 8, 8] for slot in range(32)]

    source = replace(state, checkpoint=fit["fit"]["checkpoint_sha256"])
    return {
        "path": tmp_path / "switch.json", "branch": "L429-seed157-mock-N", "state": source, "memory": memory,
        "source_dir": origin, "destination_dir": destination, "canonical_ids": canonical,
        "ordered_l_sha256": fit["labeled_ids_hash"], "ordered_u_sha256": fit["pool_ids_hash"],
        "predictions_dir": destination, "predictions_sha256": file_digest(candidate_predictions),
        "read_revealed": read_revealed,
    }, selected, requested


def test_n_origin_uses_actual_latest_feedback_and_no_invented_history(tmp_path, scientific_start):
    args, selected, requested = make_numerical_round(tmp_path, scientific_start, None)
    state, memory = adapter.advance_numeric(**args)
    assert adapter.advance_numeric(**args) == (state, memory)
    assert len(requested) == 1
    latest = state.history[-1]["records"]
    assert [row["candidate_id"] for row in latest] == selected
    assert (latest[1]["pred_V1_ml"], latest[1]["true_V1_ml"], latest[1]["error_V1_ml"]) == (2, 3.125, -1.125)
    assert memory["hypotheses"] == {}
    assert memory["rounds"]["0"]["selected"] == [{"sample_id": key} for key in selected]
    assert memory["rounds"]["0"]["feedback_interpretation"] == ""

    stage = adapter.stage_scientific(ROOT, state, endpoint_scales=SCALES, memory=memory)
    candidate_wire = json.loads(stage.messages[1]["content"])
    source = candidate_wire["acquisition_provenance"]
    assert stage.messages[0]["content"] == llm_protocol.PROMPT.read_text().strip()
    assert stage.schema == adapter.SWITCH_SCHEMA
    assert source["last_scientific_feedback_interpretation"] is None
    assert source["numerical_observation_batches"][0]["policy"] == "Current-U Gradient-IVR"
    newest = candidate_wire["memory"]["latest_feedback_ids"]
    assert set(source["numerical_observation_batches"][0]["observed_ids"]) == set(newest)
    assert {stage.context.all_row_ids[alias] for alias in newest} == set(selected)
    assert "V1_ml" not in candidate_wire["table_columns"]["candidates"]
    assert "V2_ml" not in candidate_wire["table_columns"]["candidates"]

    raw = proposal(stage)
    false_feedback = llm_protocol.assess_proposal(stage, raw)
    assert not false_feedback.valid
    assert "missing_or_unbound_feedback" in {error["code"] for error in false_feedback.errors}
    raw["feedback_interpretation"] = f"Measured prediction error at {newest[0]} suggests a local check."
    accepted = llm_protocol.assess_proposal(stage, raw)
    accepted_memory = adapter.accept_scientific(stage, accepted, accepted.canonical_ids)
    assert accepted_memory["rounds"]["1"]["feedback_interpretation"] == raw["feedback_interpretation"]
    with pytest.raises(ValueError, match="whole|complete"):
        adapter.accept_scientific(stage, accepted, accepted.canonical_ids[:-1])
    with pytest.raises(ValueError, match="current branch"):
        adapter.advance_numeric(**{**args, "branch": "sibling"})

    request_path = tmp_path / "switch-qualification" / "request.json"
    once(request_path, {"job_id": request_path.parent.name, "kind": "qualification", "attempt": 0,
                        "binding": stage.binding, "messages": stage.messages})
    with pytest.raises(ValueError, match="frozen scientific protocol"):
        gateway_dispatch._load_job(request_path)


def _hypothesis_update(observed, *, existing=None, new_support=None):
    return {
        "hypothesis_id": "H-loading", "operation": "revise" if existing else "create",
        "expected_version": 1 if existing else None, "claim": "Volume response varies with loading.",
        "revision_reason": "Record the measured response to assess transfer.", "basis": "observed_data",
        "supporting_observed_ids": [observed, new_support] if new_support else [observed],
        "contradicting_observed_ids": [], "status": "unresolved", "confidence": "low",
        "unresolved_question": "Will the response transfer across loadings?",
        "relevance_to_model_learning": "Improve local elution predictions.",
    }


def test_scientific_hypothesis_remains_until_explicit_post_switch_update(tmp_path, scientific_start):
    stage = adapter.stage_scientific(ROOT, scientific_start, endpoint_scales=SCALES, memory=None)
    initial = load_historical(ROOT, 157, 1)
    fitting_batch = [row["candidate_id"] for row in initial.history[0]["records"]]
    candidates = {stage.context.all_row_ids[key]: key for key in stage.context.candidates}
    initial_observation = next(iter(stage.context.observed))
    raw = proposal(stage, [candidates[key] for key in fitting_batch])
    raw["hypothesis_updates"] = [_hypothesis_update(initial_observation)]
    actual = llm_protocol.assess_proposal(stage, raw)
    assert actual.valid, actual.errors
    scientific_memory = adapter.accept_scientific(stage, actual, actual.canonical_ids)
    args, selected, _ = make_numerical_round(tmp_path, initial, scientific_memory)
    switched, numerically_extended = adapter.advance_numeric(**args)
    assert numerically_extended["rounds"]["0"] == scientific_memory["rounds"]["0"]
    assert numerically_extended["hypotheses"] == scientific_memory["hypotheses"]
    stage = adapter.stage_scientific(ROOT, switched, endpoint_scales=SCALES, memory=numerically_extended)
    restored_wire = json.loads(stage.messages[1]["content"])
    prior = restored_wire["acquisition_provenance"]["last_scientific_feedback_interpretation"]
    assert prior == {"source_round": 0, "text": "NO_PRIOR_BATCH"}
    assigned_hypothesis = restored_wire["memory"]["hypotheses"][0]
    assert assigned_hypothesis["version"] == 1 and assigned_hypothesis["status"] == "unresolved"
    latest = restored_wire["memory"]["latest_feedback_ids"][0]
    raw = proposal(stage)
    raw["feedback_interpretation"] = f"Observed response at {latest} suggests a new condition comparison."
    raw["hypothesis_updates"] = [
        _hypothesis_update(assigned_hypothesis["supporting_observed_ids"][0], existing=True, new_support=latest),
    ]
    accepted = llm_protocol.assess_proposal(stage, raw)
    assert accepted.valid, accepted.errors
    revised = adapter.accept_scientific(stage, accepted, accepted.canonical_ids)
    assert revised["hypotheses"]["H-loading"][-1]["version"] == 2
    assert revised["hypotheses"]["H-loading"][-1]["supporting_observed_ids"][-1] in selected
    forged = deepcopy(numerically_extended)
    forged["rounds"]["1"]["batch_review"] = "Fabricated scientific interpretation"
    forged["snapshot_sha256"] = digest({key: val for key, val in forged.items() if key != "snapshot_sha256"})
    with pytest.raises(ValueError, match="scientific provenance"):
        adapter.stage_scientific(ROOT, switched, endpoint_scales=SCALES, memory=forged)


@pytest.mark.parametrize("corruption", ["predictions", "bank", "checkpoint", "ordered_support", "reveal"])
def test_corrupt_chain_cannot_read_labels(tmp_path, scientific_start, corruption):
    args, _, requested = make_numerical_round(tmp_path, scientific_start, None)
    path = {
        "predictions": "selected_predictions.npy", "bank": "acquisition_artifacts/gradient_bank.npy",
        "checkpoint": "model/best.pt", "reveal": "reveal_receipt.json",
    }.get(corruption)
    if corruption == "ordered_support":
        args["ordered_l_sha256"] = digest("a different ordered L")
    elif corruption == "reveal":
        receipt_path = args["source_dir"] / path
        value = read(receipt_path)
        value["label_access"]["roles"] = "test"
        receipt_path.write_text(json.dumps(value))
    else:
        (args["source_dir"] / path).write_bytes(b"changed")
    with pytest.raises((ValueError, RuntimeError)):
        adapter.advance_numeric(**args)
    assert not requested and not args["path"].exists()


def test_two_n_rounds_preserve_order_and_only_latest_batch_is_latest_feedback(tmp_path, scientific_start):
    args, first_ids, _ = make_numerical_round(tmp_path / "first", scientific_start, None)
    first, memory = adapter.advance_numeric(**args)
    ordered_l = [*scientific_start.provenance["expected_observed"], *first_ids]
    ordered_u = first.provenance["expected_candidates"]
    args, second_ids, _ = make_numerical_round(tmp_path / "second", first, memory,
                                              ordered_support=(ordered_l, ordered_u))
    second, memory = adapter.advance_numeric(**args)
    stage = adapter.stage_scientific(ROOT, second, endpoint_scales=SCALES, memory=memory)
    wire = json.loads(stage.messages[1]["content"])
    latest = wire["memory"]["latest_feedback_ids"]
    assert {stage.context.all_row_ids[alias] for alias in latest} == set(second_ids)
    assert len(wire["acquisition_provenance"]["numerical_observation_batches"]) == 2
    assert set(first_ids).isdisjoint(second_ids)
    assert memory["hypotheses"] == {}


@pytest.fixture
def synthetic_numerical_archive(tmp_path):
    from src.qgeognn_al.active_learning_v2.scientist_full_delivery import encode_catalog
    from src.qgeognn_al.active_learning_v2.scientist_selector import ReadOnlyCatalog

    ids = [f"{index:020x}" for index in range(461)]
    labeled, pool = ids[:333], ids[333:]
    condition = {"PE/EA": "20/1", "Density g/ml": 1.0, "V/ul": 5.0,
                 "loading solvent": "EA", "Volume of loading solvent/ul": 100.0}

    def card(name):
        return {"id": name, "smiles": "CCO", "conditions": condition}

    candidates = [{**card(name), **{f"pred_{quantile}_ml": number
                                  for number, quantile in enumerate(QUANTILES, 1)},
                   "pred_V1_ml": 2.0, "pred_V2_ml": 5.0} for name in pool]
    observed = [{**card(name), "V1_ml": 1.0, "V2_ml": 4.0, "record_kind": "initial_L333"} for name in labeled]
    initial_packet = {
        "seed": 157, "round": 0, "active_label_count": 333, "candidate_count": len(pool),
        "study_version": "mock", "selection_count": 32, "objective": "test",
        "validation_test_records": 0, "delivery": "all_candidates_one_request", "observed_count": len(labeled),
        "memory": {"previous_hypotheses": [], "previous_feedback_interpretation": "",
                   "previous_batch_rationale": "", "previous_selected_ids": [],
                   "recent_outcomes": [], "high_error_measured_examples": [], "memory_policy": "mock"},
        **encode_catalog(ReadOnlyCatalog(candidates, observed, [], salt="mock")),
    }
    initial_packet["packet_sha256"] = digest(initial_packet)
    provenance = {"expected_candidates": sorted(pool), "expected_observed": sorted(labeled),
                  "split_sha256": digest("mock split"), "ordered_L_sha256": stable_hash(labeled),
                  "ordered_U_sha256": stable_hash(pool)}
    anchor = adapter.FrozenState(157, 0, "", initial_packet, [], [], provenance)
    historical_root = tmp_path / "past"
    historical_root.mkdir()
    expected_batches = []
    nodes = {}
    for index in range(3):
        args, picked, _ = make_numerical_round(tmp_path / f"arrange-{index}", replace(anchor, round=index), None,
                                              ordered_support=(labeled, pool), quantile_shift=index)
        args["source_dir"].rename(historical_root / f"round_{index:02d}")
        expected_batches.append(tuple(picked))
        labeled = [*labeled, *picked]
        pool = [sample_id for sample_id in pool if sample_id not in picked]
    args["destination_dir"].rename(historical_root / "round_03")
    for index, budget in enumerate((333, 365, 397, 429)):
        path = historical_root / f"round_{index:02d}" / "fit_receipt.json"
        node = read(path)
        nodes[str(budget)] = {"checkpoint_sha256": node["fit"]["checkpoint_sha256"],
                              "fit_receipt_sha256": file_digest(path),
                              "ordered_l_sha256": node["labeled_ids_hash"], "ordered_u_sha256": node["pool_ids_hash"]}
    end = nodes["429"]
    final_predictions = historical_root / "round_03" / adapter.CANDIDATE_PREDICTIONS
    opened = []

    def read_revealed(chosen):
        assert chosen == expected_batches[len(opened)]
        opened.append(chosen)
        return [[7.0, 10.0] for _ in chosen]

    return {
        "anchor": replace(anchor, checkpoint=nodes["333"]["checkpoint_sha256"]),
        "archive_root": historical_root, "canonical_ids": ids, "read_revealed": read_revealed,
        "archive_admission": {"origin": "N", "task_d_arm": "A", "seed": 157, "archive_status": "VERIFIED",
                              "task_d_fit_nodes": nodes},
        "prediction_binding": {"checkpoint_sha256": end["checkpoint_sha256"], "ordered_u_sha256": end["ordered_u_sha256"],
                               "predictions_sha256": file_digest(final_predictions)},
        "predictions_path": final_predictions,
    }, expected_batches, opened


def test_restores_three_archived_n_rounds_from_only_final_u(synthetic_numerical_archive, monkeypatch):
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3 import runner
    from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.metadata_view import Metadata

    args, expected_batches, opened = synthetic_numerical_archive
    assert list(args["archive_root"].glob("round_*/*predictions.csv.gz")) == [args["predictions_path"]]
    state, memory = adapter.restore_numeric_origin(**args)
    assert state.round == 3 and state.checkpoint == args["prediction_binding"]["checkpoint_sha256"]
    assert state.provenance["checkpoint_state_sha256"] == digest("state 3")
    assert state.provenance["input_sha256"] == digest(state.packet)
    assert opened == expected_batches
    assert memory["facts"] == {} and memory["hypotheses"] == {}
    assert len(memory["rounds"]) == 3
    assert [step["records"][0]["pred_V1_ml"] for step in state.history] == [2.0, 3.0, 4.0]
    assert [step["records"][0]["error_V2_ml"] for step in state.history] == [-5.0, -4.0, -3.0]
    meta = {key: Metadata(key, index, "CCO", "CCO", "1", "4g", "", "Mock", "AR", "1", "5", "EA",
                          "100", "20/1", "10") for index, key in enumerate(args["canonical_ids"])}
    monkeypatch.setattr(runner, "load_4g_metadata", lambda root: meta)
    stage = adapter.stage_scientific(ROOT, state, endpoint_scales=SCALES, memory=memory)
    wire = json.loads(stage.messages[1]["content"])
    assert (wire["observed_count"], wire["candidate_count"]) == (429, 32)
    assert wire["acquisition_provenance"]["last_scientific_feedback_interpretation"] is None
    assert len(wire["acquisition_provenance"]["numerical_observation_batches"]) == 3
    latest_ids = wire["memory"]["latest_feedback_ids"]
    assert {stage.context.all_row_ids[alias] for alias in latest_ids} == set(expected_batches[-1])
    assert all(stage.context.observed[alias]["acquisition_round"] == 2 for alias in latest_ids)
    reply = proposal(stage)
    reply["feedback_interpretation"] = f"Measured error at {latest_ids[0]} suggests a local condition comparison."
    decision = llm_protocol.assess_proposal(stage, reply)
    assert decision.valid
    accepted = adapter.accept_scientific(stage, decision, decision.canonical_ids)
    assert len(accepted["rounds"]) == 4


@pytest.mark.parametrize("corruption", ["fit_receipt", "predictions", "ordered_predictions", "anchor_packet"])
def test_restore_archived_n_rejects_before_observations(synthetic_numerical_archive, corruption):
    args, _, opened = synthetic_numerical_archive
    if corruption == "fit_receipt":
        args["archive_admission"]["task_d_fit_nodes"]["397"]["fit_receipt_sha256"] = "f" * 64
    elif corruption == "predictions":
        args["prediction_binding"]["predictions_sha256"] = "f" * 64
    elif corruption == "anchor_packet":
        args["anchor"].packet["active_label_count"] += 1
    else:
        path = args["predictions_path"]
        with gzip.open(path, "rt") as original:
            header, *rows = original.readlines()
        with gzip.open(path, "wt") as altered:
            altered.writelines([header, *reversed(rows)])
        args["prediction_binding"]["predictions_sha256"] = file_digest(path)
    with pytest.raises(ValueError, match="GPFS admission|candidate predictions|packet hash"):
        adapter.restore_numeric_origin(**args)
    assert opened == []
