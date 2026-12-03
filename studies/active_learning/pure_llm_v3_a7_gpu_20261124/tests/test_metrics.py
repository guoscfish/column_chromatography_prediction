import json

import pytest

from studies.active_learning.pure_llm_v3_20261124.pure_llm_v3.records import file_digest, once
from studies.active_learning.pure_llm_v3_a7_gpu_20261124.a7_gpu import metrics


def test_auc_uses_raw_curve_without_smoothing_or_bridge():
    values = [{"active_labels": n, metrics.SCORE: v} for n, v in zip([333, 365, 397], [1.0, 0.5, 0.7])]
    assert metrics.aulc(values) == pytest.approx(0.675)
    assert metrics.aulc(values[:1]) is None
    with pytest.raises(ValueError, match="contiguous"):
        metrics.aulc(values[::2])


def test_snapshot_preserves_physical_logical_and_label_denominators(tmp_path):
    run = tmp_path
    seed = run / "seed_157"
    initial = seed / "initial"
    initial_metrics = initial / "anchor/validation_metrics.json"
    once(initial_metrics, {metrics.SCORE: 0.5, "training_seconds": 23.0})
    once(initial / "initial.json", {"fit_path": "anchor",
                                    "validation_metrics_sha256": file_digest(initial_metrics)})
    first = seed / "round_00/turn_00"
    once(first / "request.json", {})
    began = {"request_id": "mock-a", "attempt": 0, "attempt_id": "one"}
    once(first / "attempt_00.started.json", began)
    once(first / "attempt_00.terminal.json", {**began, "status": "retryable", "error": "http_429",
                                             "elapsed_seconds": 1.25})
    once(first / "attempt_01.started.json", {**began, "attempt": 1, "attempt_id": "two"})
    report = metrics.snapshot(run)
    assert (report["planned_rounds"], report["target_labels"]) == (36, 1485)
    assert tuple(report["formal_seed_milestones"]) == ("525", "813", "1005", "1485")
    pending = report["seeds"][0]
    assert pending["latest_budget"] == 333
    assert pending["training_seconds_observed"] == 0
    assert pending["total_logical_requests_logged"] == 1
    assert pending["total_physical_attempts_started"] == 2
    assert pending["total_complete_logical_responses"] == 0
    assert pending["rounds"][0]["open_or_unreconciled_attempts"] == 1
    assert pending["transport_failures"] == {"http_429": 1}
    assert pending["first_response_legality"]["fraction"] is None


def test_local_repair_preservation_compares_full_locked_choices():
    locked = {"candidate_id": "C-1", "reason": "Reason with bound evidence",
              "references": [{"reference_id": "O-2"}]}
    changed = {"candidate_id": "C-2", "reason": "Original reason"}
    decision = {"state": "rejected"}
    answer = {"text": json.dumps({"choices": [locked, changed]})}
    summary = metrics._repair_metrics(
        [locked, {**changed, "reason": "Rewritten"}], {"decision": decision, "answer": answer},
        {"locked_choice_slots": [0, 1]},
    )
    assert summary == {"initial_locked_choices": 2, "retained_initial_legal_id_count": 2,
                       "retained_initial_legal_choice_count": 1}


def test_pilot_scope_and_frozen_acquisition_diagnostics(tmp_path):
    once(tmp_path / "formal_contract.json", {
        "profile": {"confirmation_seeds": [157, 887, 2357], "target_labels": 653,
                    "requires_initial_qualification": False},
    })
    report = metrics.snapshot(tmp_path)
    assert report["planned_rounds"] == 10 and report["target_labels"] == 653
    assert [row["seed"] for row in report["seeds"]] == [157, 887, 2357]
    assert not report["scope_complete"]

    round_dir = tmp_path / "seed_157" / "round_00"
    selection = round_dir / "selection.json"
    base = dict.fromkeys(metrics.CONDITION_AXES, "")
    base.update({"CAS": "1", "column_specs": "4g", "purity_raw": "99%",
                 "PE/EA": "5/1", "flow": "2", "density": "1",
                 "sample_volume": "5", "loading_solvent": "DCM", "loading_solvent_volume": "20"})
    once(selection, {"choices": [{"candidate_id": "C-1"}, {"candidate_id": "C-2"},
                                  {"candidate_id": "C-3"}], "hypothesis_updates": []})
    freeze = {"selection_file_sha256": file_digest(selection), "freeze_sha256": "f" * 64}
    observed = {"O-1": {"molecule_id": "M-1", "conditions": base}}
    candidates = {"C-1": {"molecule_id": "M-1", "conditions": {**base, "flow": "3"}},
                  "C-2": {"molecule_id": "M-2", "conditions": base},
                  "C-3": {"molecule_id": "M-2", "conditions": {**base, "flow": "3", "PE/EA": "8/1"}}}
    metrics.record_batch_diagnostics(round_dir, freeze, candidates, observed)
    report = metrics.optional(round_dir / metrics.ACQUISITION_DIAGNOSTICS)
    assert report["freeze_sha256"] == freeze["freeze_sha256"]
    assert report["new_molecules"] == 1 and report["row_fraction_on_new_molecules"] == pytest.approx(2 / 3)
    assert report["condition_coverage"]["complete_profiles"]["added"] == 2
    assert report["same_molecule_pairs"]["within_batch"]["multifactor"] == 1
    assert report["same_molecule_pairs"]["with_existing_observations"]["single_factor"] == 1


def test_status_binds_diagnostics_to_the_on_disk_freeze_file(tmp_path):
    choices = [{"candidate_id": f"C-{index:04}", "molecule_id": "M-0001"} for index in range(32)]
    selection = tmp_path / "selection.json"
    once(selection, {"choices": choices})
    freeze = {"batch_ids": [choice["candidate_id"] for choice in choices],
              "selection_file_sha256": file_digest(selection), "accepted_logical_index": 0}
    freeze_file = tmp_path / "batch_freeze.json"
    once(freeze_file, freeze)
    diagnostics = {"freeze_sha256": file_digest(freeze_file),
                   "selection_file_sha256": file_digest(selection)}
    once(tmp_path / metrics.ACQUISITION_DIAGNOSTICS, diagnostics)
    assert metrics._batch_summary(tmp_path, freeze, {0: {"decision": {"state": "legal"}, "answer": {}}})[
        "acquisition_diagnostics"] == diagnostics


def test_baseline_snapshot_completes_at_frozen_l493_budget(tmp_path):
    once(tmp_path / "formal_contract.json", {
        "profile": {"arm": metrics.BASELINE_ARM, "confirmation_seeds": list(metrics.SEEDS), "target_labels": 493,
                    "requires_initial_qualification": False},
    })
    choices = [{"candidate_id": f"C-{index:04}", "molecule_id": "M-0001"} for index in range(metrics.BATCH)]
    for seed in metrics.SEEDS:
        directory = tmp_path / f"seed_{seed}"
        once(directory / "seed_contract.json", {"formal_run": {"mock": False}})
        initial = directory / "initial/anchor/validation_metrics.json"
        once(initial, {metrics.SCORE: 1.0})
        once(directory / "initial/initial.json", {"fit_path": "anchor", "validation_metrics_sha256": file_digest(initial)})
        for index in range(5):
            current = directory / f"round_{index:02d}"
            next_round = directory / f"round_{index + 1:02d}"
            once(current / "turn_00/request.json", {})
            decision_file = current / "turn_00/decision.json"
            once(decision_file, {"state": "legal"})
            selection_file = current / "selection.json"
            once(selection_file, {"choices": choices})
            freeze_file = current / "batch_freeze.json"
            once(freeze_file, {"accepted_logical_index": 0, "selection_file_sha256": file_digest(selection_file),
                               "batch_ids": [choice["candidate_id"] for choice in choices],
                               "baseline_decision_sha256": file_digest(decision_file)})
            validation_file = next_round / "fit_000/validation_metrics.json"
            once(validation_file, {metrics.SCORE: 1 - 0.1 * (index + 1)})
            once(next_round / "transition.json", {"selection_freeze_sha256": file_digest(freeze_file),
                                                 "fit_path": "fit_000", "validation_metrics_sha256": file_digest(validation_file)})
    report = metrics.snapshot(tmp_path)
    assert (report["planned_rounds"], report["target_labels"]) == (5, 493)
    assert report["scope_complete"] and report["five_seed_complete"]
    assert [row["latest_budget"] for row in report["seeds"]] == [493] * 5
    assert tuple(report["formal_seed_milestones"]) == ("493",)
    assert report["formal_seed_milestones"]["493"][metrics.SCORE] == {"n": 5, "mean": 0.5, "sample_sd": 0.0}
    assert report["formal_label_aulc_L333_L493"] == {"n": 5, "mean": pytest.approx(0.75), "sample_sd": 0.0}


def test_baseline_snapshot_preserves_l1485_scope(tmp_path):
    once(tmp_path / "formal_contract.json", {
        "profile": {"arm": metrics.BASELINE_ARM, "confirmation_seeds": list(metrics.SEEDS), "target_labels": 1485},
    })
    report = metrics.snapshot(tmp_path)
    assert (report["planned_rounds"], report["target_labels"]) == (36, 1485)
    assert tuple(report["formal_seed_milestones"]) == ("525", "813", "1005", "1485")


def test_baseline_status_distinguishes_local_replacements_and_full_replans(tmp_path):
    choices = [{"candidate_id": f"C-{index:04}", "molecule_id": "M-0001"} for index in range(metrics.BATCH)]
    initial_ids = ["C-9999", *[choice["candidate_id"] for choice in choices[1:-1]]]
    diagnostics = {"mode": "patch", "candidate_ids": initial_ids, "append_count": 1}
    once(tmp_path / "turn_01/request.json", {"payload": {"input": [{}, {}, {
        "content": "Instructions\n" + json.dumps(diagnostics),
    }]}})
    once(tmp_path / "turn_01/decision.json", {"state": "legal", "reconsidered_slots": [0, 2], "replacement_slots": [0]})
    selection = tmp_path / "selection.json"
    once(selection, {"choices": choices})
    once(tmp_path / "batch_freeze.json", {"accepted_logical_index": 1, "selection_file_sha256": file_digest(selection),
                                        "batch_ids": [choice["candidate_id"] for choice in choices],
                                        "baseline_decision_sha256": file_digest(tmp_path / "turn_01/decision.json")})
    report = metrics._round_metrics(tmp_path, 0, baseline=True)
    assert report["local_repair_requests_logged"] == 1 and report["full_replan_requests_logged"] == 0
    assert report["automatic_correction"] == {
        "mode": "patch", "reconsidered_slots": [0, 2], "appended_candidate_count": 1,
        "replacements": [{"slot": 0, "previous_candidate_id": "C-9999", "candidate_id": "C-0000"}],
    }
    first = {"answer": {"text": "```json\n" + json.dumps({"candidate_ids": initial_ids}) + "\n```"}}
    replan = {"repair": {"mode": "full_replan"}, "decision": {"state": "legal"}}
    assert metrics._baseline_correction(choices, {0: first, 1: replan}, 1) == {
        "mode": "full_replan", "new_candidates_relative_to_first_plan": 2,
    }
