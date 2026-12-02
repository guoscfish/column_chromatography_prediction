import json

import pytest

from src.qgeognn_al.artifacts import sha256_file

from studies.active_learning.numerical_al_v3_long_horizon_20261129.compute_snapshot import collect


def test_main_auxiliary_and_selection_wall_are_not_double_charged(tmp_path):
    run = tmp_path / "rounds/hybrid-157"
    for round_index, labels, anchor in ((3, 429, True), (4, 461, False)):
        directory = run / f"round_{round_index:02d}"
        directory.mkdir(parents=True)
        identity = {"method": "hybrid", "seed": 157, "round": round_index, "active_labels": labels}
        fit = directory / "fit_receipt.json"
        fit.write_text(json.dumps({
            **identity, "test_truth_access_count": 0, "reused_stage_a": anchor,
            "fit": {"training_seconds": 70}, "fit_wall_seconds": 5 if anchor else 83,
            "diagnostic_wall_seconds": 1, "training_timing": {"peak_allocated_cuda_bytes": 160 if anchor else 850},
        }))
        if anchor:
            (directory / "selection_receipt.json").write_text(json.dumps({
                **identity, "test_truth_access_count": 0, "fit_receipt_sha256": sha256_file(fit),
                "auxiliary_fits": [{"reused": False, "training_seconds": 32} for _ in range(2)],
                "elapsed_seconds": 75,
            }))
    report = collect(tmp_path, 813)
    assert report["counts"] == {"main_fits": 1, "auxiliary_fits": 2, "reused_start_fits": 1}
    assert len(report["by_method"]) == 1
    cost = report["by_method"][0]
    assert cost["main_training_seconds"] == 70
    assert cost["auxiliary_training_seconds"] == 64
    assert cost["instrumented_pipeline_wall_seconds"] == 165
    assert cost["main_peak_cuda_bytes"] == 850
    with pytest.raises(ValueError, match="registered"):
        collect(tmp_path, 1485)
