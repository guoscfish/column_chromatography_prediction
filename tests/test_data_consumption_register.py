"""The active data register and frozen E0 inputs must survive a clean checkout."""

import json
import sys

import pytest

from src.qgeognn_al import resources
from src.qgeognn_al.artifacts import sha256_file


def test_data_consumption_register_consistency():
    register = json.loads((resources.ROOT / "docs/data_consumption_register.json").read_text())
    datasets = {item["dataset_id"]: item for item in register["datasets"]}
    assert set(datasets) == {"4g", "8g", "25g", "40g", "C18", "CN", "NH2", "DCM"}
    for name, item in datasets.items():
        assert item["source_file"] == f"dataset/dataset_{name}.csv"
        assert sha256_file(resources.ROOT / item["source_file"]) == item["source_sha256"]
        assert item["outcomes_inspected"] and item["developmental_available"]
        assert not item["pristine_confirmatory_available"]
        assert {"training_use", "validation_model_selection", "test_truth_read", "notes"} <= item.keys()
    assert {"G0", "E1", "E4", "S1", "T1", "T1b-1"} <= set(datasets["8g"]["experiments"])
    protocol = json.loads((resources.ROOT / "studies/4g/reference/protocol_v1.json").read_text())
    for name in protocol["domains"]:
        item = datasets[name]
        assert protocol["version"] in item["experiments"]
        assert item["training_use"] and item["validation_model_selection"]


def test_e0_inputs_and_regenerated_splits(tmp_path, monkeypatch):
    from scripts import run_e0_4g_baseline as baseline

    monkeypatch.setattr(sys, "argv", [
        "run_e0_4g_baseline.py", "--reuse-cache", "--prepare-only", "--output-dir", str(tmp_path),
    ])
    baseline.main()
    # E0 row and compound split hashes from the original artifact manifest.
    assert sha256_file(tmp_path / "split_seed_42.csv") == (
        "9a758e115c63cc9de2491d483b224d2e4c4b88fd6aadabaf7a45d4e73263b198"
    )
    assert sha256_file(tmp_path / "compound_group_split_seed_42.csv") == (
        "499cef7ed74014aaaa840830400fdf8ccff2597e29c07f9c6290ba509580be5f"
    )
    resources.verify_baseline()


def test_baseline_rejects_changed_digest(tmp_path, monkeypatch):
    manifest = json.loads(resources.PROTECTED_ARTIFACTS.read_text())
    manifest["artifacts"][0]["sha256"] = "0" * 64
    changed = tmp_path / "manifest.json"
    changed.write_text(json.dumps(manifest))
    monkeypatch.setattr(resources, "PROTECTED_ARTIFACTS", changed)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resources.verify_baseline()
