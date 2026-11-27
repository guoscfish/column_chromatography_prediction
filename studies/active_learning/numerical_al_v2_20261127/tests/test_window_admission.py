import json

import pandas as pd
import pytest

from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127.summarize_cuda_windows import (
    CONFIG,
    SEEDS,
    STUDY,
    advancement_result,
)


@pytest.fixture
def admission(tmp_path):
    candidates = CONFIG["stage_a"]["methods"]
    statuses = [{"method": method, "seed": seed, "status": "COMPLETE"} for method in candidates for seed in SEEDS]
    windows = {f"{method}-{seed}": [f"receipt{j}" for j in range(4)] for method in candidates for seed in SEEDS}
    scores = pd.DataFrame([
        {"method": method, "seed": seed, "delta_nrmse_aulc": -0.01 if method == "qbc32" else 0.001,
         "delta_final_nrmse": -0.02 if method == "qbc32" else 0.005}
        for method in candidates for seed in SEEDS
    ])
    receipt = {
        "stage": "A",
        "frozen_config_sha256": sha256_file(STUDY / "FROZEN_CONFIG.json"),
        "test_truth_access_count": 0,
        "verified_window_round_receipts": windows,
        "methods_with_complete_audit": candidates,
        "total_cost_seconds": {method: 100.0 for method in candidates},
    }
    for name, key in (
        ("validation_local_response.csv", "response_sha256"),
        ("outgoing_batch_geometry.csv", "geometry_sha256"),
        ("window_round_mechanisms.csv", "window_round_mechanisms_sha256"),
    ):
        artifact = tmp_path / name
        artifact.write_text("fixture\n")
        receipt[key] = sha256_file(artifact)
    path = tmp_path / "local_response_audit.json"
    path.write_text(json.dumps(receipt))
    return statuses, path, windows, scores, candidates


def test_favorable_arm_stays_pending_while_one_window_is_incomplete(admission):
    statuses, path, windows, scores, candidates = admission
    statuses[-1]["status"] = "INCOMPLETE"
    assert advancement_result(statuses, path, windows, scores, candidates) == (
        "PENDING", "stage_a_windows_incomplete", [],
    )


def test_missing_or_stale_local_audit_stays_pending(admission):
    statuses, path, windows, scores, candidates = admission
    assert advancement_result(statuses, None, windows, scores, candidates)[0] == "PENDING"
    windows[f"qbc32-{SEEDS[0]}"] = ["replacement"]
    assert advancement_result(statuses, path, windows, scores, candidates) == (
        "PENDING", "local_response_audit_window_receipts_changed", [],
    )


def test_tampered_geometry_file_cannot_support_advancement(admission):
    statuses, path, windows, scores, candidates = admission
    (path.parent / "outgoing_batch_geometry.csv").write_text("different fixture\n")
    with pytest.raises(RuntimeError, match="misses verified artifact"):
        advancement_result(statuses, path, windows, scores, candidates)


def test_sealed_complete_matrix_can_advance_only_eligible_arm(admission):
    statuses, path, windows, scores, candidates = admission
    assert advancement_result(statuses, path, windows, scores, candidates) == (
        "GO", "all_frozen_stage_a_windows_audited", ["qbc32"],
    )
    scores.loc[scores.method == "qbc32", "delta_final_nrmse"] = 0.01
    assert advancement_result(statuses, path, windows, scores, candidates)[0] == "NO-GO"
