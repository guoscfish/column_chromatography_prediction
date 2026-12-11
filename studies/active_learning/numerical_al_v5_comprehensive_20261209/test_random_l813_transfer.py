import json

import pytest

from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import run_v3
from studies.active_learning.numerical_al_v5_comprehensive_20261209.random_l813_transfer import (
    ANCHORS, STAGE_A, V3, compare, manifest, required_paths,
)


def source_tree(root, seeds):
    for relative in required_paths(seeds):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(relative))
    terminal = {f"{method}-{seed}": "external" for method in run_v3.METHODS for seed in run_v3.SEEDS}
    for seed in seeds:
        terminal[f"random-{seed}"] = sha256_file(root / V3 / "rounds" / f"random-{seed}/round_15/fit_receipt.json")
    completion = {"target": 813, "trajectories": len(terminal), "test_truth_access_count": 0,
                  "terminal_fit_receipts_sha256": terminal, **run_v3.expected_fits(15)}
    (root / V3 / "phase_1_completed.json").write_text(json.dumps(completion))


def test_exact_targeted_random_archive_scope():
    paths = {str(path) for path in required_paths([157])}
    stage = f"{STAGE_A}/windows/random-157"
    archive = f"{V3}/rounds/random-157"
    assert f"{archive}/round_15/model/predictions.csv.gz" in paths
    assert f"{archive}/round_14/reveal_receipt.json" in paths
    assert f"{stage}/round_03/model/history.csv" in paths
    assert f"{ANCHORS}/random-157/rounds/random/round_00/model/best.pt" in paths
    assert not any("round_16" in path or "gradient_bank" in path or "12203" in path for path in paths)
    assert len(paths) == 112


def test_manifest_detects_stale_and_missing_without_changing_inputs(tmp_path):
    seeds = [157]
    source_tree(tmp_path, seeds)
    frozen = manifest(tmp_path, seeds)
    assert compare(tmp_path, frozen) == ([], [])
    missing = f"{V3}/rounds/random-157/round_03/labeled_indices.npy"
    stale = f"{STAGE_A}/windows/random-157/round_03/model/history.csv"
    (tmp_path / missing).unlink()
    (tmp_path / stale).write_text("wrong content")
    assert compare(tmp_path, frozen) == ([missing], [stale])
    assert (tmp_path / stale).read_text() == "wrong content"
    frozen["files"]["../../../unrelated"] = {"size": 1, "sha256": "ignored"}
    with pytest.raises(ValueError, match="exact registered"):
        compare(tmp_path, frozen)


def test_manifest_blocks_changed_l813_terminal(tmp_path):
    seed = 157
    source_tree(tmp_path, [seed])
    path = tmp_path / V3 / "rounds" / f"random-{seed}/round_15/fit_receipt.json"
    path.write_text("changed")
    with pytest.raises(RuntimeError, match="no longer matches"):
        manifest(tmp_path, [seed])
