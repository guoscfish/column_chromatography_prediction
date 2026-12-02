"""Check phase boundaries without querying or taking a real GPU lease."""

from pathlib import Path

import pytest

from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json

from studies.active_learning.numerical_al_v3_long_horizon_20261129 import handoff


def seal_fixture(root, target, methods):
    rounds, main, aux = handoff.registered_counts(target, methods)
    checkpoints = {}
    for method in methods:
        for seed in handoff.CONFIG["seeds"]:
            route = f"{method}-{seed}"
            fit = root / "rounds" / route / f"round_{rounds:02d}" / "fit_receipt.json"
            atomic_json(fit, {"method": method, "seed": seed, "active_labels": target, "test_truth_access_count": 0})
            checkpoints[route] = sha256_file(fit)
    completion = handoff.completion_path(root, target, methods)
    atomic_json(completion, {
        "target": target, "main_fits": main, "auxiliary_fits": aux, "test_truth_access_count": 0,
        "trajectories": len(checkpoints), "terminal_fit_receipts_sha256": checkpoints,
    })
    return completion


def test_terminal_contract_binds_all_expected_trajectories_and_stops_l1005(tmp_path):
    resolution = seal_fixture(tmp_path, 1005, handoff.METHODS)
    assert handoff.completion_check(tmp_path, 1005, handoff.METHODS) == resolution
    assert handoff.registered_counts(1005, handoff.PRIORITY) == (21, 375, 180)
    assert handoff.registered_counts(813, handoff.METHODS) == (15, 375, 120)
    terminal = tmp_path / "rounds" / "random-157" / "round_21"
    atomic_json(terminal / "selection_receipt.json", {"not_allowed": True})
    with pytest.raises(RuntimeError, match="terminal fit changed"):
        handoff.completion_check(tmp_path, 1005, handoff.METHODS)


def test_sealed_report_is_reused_and_modified_report_is_rejected(tmp_path, monkeypatch):
    root = tmp_path / "run"
    control = tmp_path / "handoff"
    control.mkdir()
    closure = seal_fixture(root, 813, handoff.METHODS)
    config_sha = sha256_file(handoff.CONFIG_PATH)
    calls = []

    def run_report(module, root_path, target, _workdir, _log, *options):
        calls.append(module)
        assert root_path == root
        if module == "summarize":
            target.mkdir()
            (target / "per_round.csv").write_text("new_main_fits\n375\n")
            (target / "batches.csv").write_text("new_auxiliary_fits\n120\n")
            atomic_json(target / "phase_1_review.json", {
                "decision": "CONTINUE_TO_L1005", "phase_1_completed_sha256": sha256_file(closure),
                "frozen_config_sha256": config_sha, "test_truth_access_count": 0, "validation_rows": 480,
            })
        elif module == "analyze_mechanisms":
            target.mkdir()
            atomic_json(target / "mechanism_receipt.json", {
                "frozen_config_sha256": config_sha, "fits": 0, "new_label_reveals": 0, "test_truth_access_count": 0,
                "counts": {"round_coverage": 405}, "artifacts_sha256": {},
            })
        elif module == "phase_integrity":
            assert options == ("--target", "813")
            atomic_json(target, {
                "status": "PASS", "target": 813, "main_fits": 375, "auxiliary_fits": 120,
                "ordered_transitions": 375, "trajectories": 30, "test_truth_access_count": 0,
                "completion_sha256": sha256_file(closure),
            })
        elif module == "compute_snapshot":
            atomic_json(target, {
                "labels_through": 813, "frozen_config_sha256": config_sha,
                "counts": {"main_fits": 375, "auxiliary_fits": 120, "reused_start_fits": 30},
            })

    monkeypatch.setattr(handoff, "run_report", run_report)
    monkeypatch.setattr(handoff, "write_human_reports", lambda *_: {"state": "GENERATOR_UNAVAILABLE"})
    genuine = handoff.prepare_reports(root, control, 813, handoff.METHODS)
    assert handoff.prepare_reports(root, control, 813, handoff.METHODS) == genuine
    assert calls == ["summarize", "analyze_mechanisms", "phase_integrity", "compute_snapshot"]
    (genuine / "summary" / "phase_1_review.json").write_text("{}")
    with pytest.raises(RuntimeError, match="analysis changed"):
        handoff.prepare_reports(root, control, 813, handoff.METHODS)


def test_phase_one_complete_receipt_and_lock_prevent_early_advance(tmp_path, monkeypatch):
    phase1 = tmp_path / "control"
    phase1.mkdir()
    run_root = tmp_path / "run"

    class Args:
        output = run_root
        phase_one_control = phase1
        poll_seconds = 1

    completion = seal_fixture(run_root, 813, handoff.METHODS)
    assert isinstance(completion, Path)
    with (phase1 / "supervisor.lock").open("a") as holder:
        handoff.fcntl.flock(holder, handoff.fcntl.LOCK_EX | handoff.fcntl.LOCK_NB)
        waited = []
        monkeypatch.setattr(handoff.time, "sleep", lambda seconds: (
            waited.append(seconds), handoff.fcntl.flock(holder, handoff.fcntl.LOCK_UN)
        ))
        states = []
        handoff.wait_for_first(Args(), states.append)
    assert waited == [1]
    assert states == ["WAITING_FOR_L813"]
