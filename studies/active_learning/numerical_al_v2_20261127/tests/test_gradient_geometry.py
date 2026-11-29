"""Regression and gradient oracle checks for the study-local selectors."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.qgeognn_al.active_learning_v2.lcmd import lcmd_tp_select
from src.qgeognn_al.active_learning_v2.uncertainty import ensemble_uncertainty_select

from studies.active_learning.numerical_al_v2_20261127.gradients import extract_bank
from studies.active_learning.numerical_al_v2_20261127.numerical_selectors import (
    fixed_chemical_distances, hybrid_top25_v2, joint_coverage_select, latent_distances, lcmd_tp_v2, population_qbc,
)


def test_zero_distance_nonempty_cluster_regression():
    train = np.array([[0.0], [9.0]])
    pool = np.tile(train[1], (5, 1))
    with pytest.raises(RuntimeError, match="empty largest cluster"):
        lcmd_tp_select(pool, train, 5)
    result = lcmd_tp_v2(pool, train, 5)
    np.testing.assert_array_equal(result.selected_pool_positions, np.arange(5))
    assert {row["selected_from_center"] for row in result.trace} == {1}


def test_lcmd_keeps_ordinary_ranking():
    rng = np.random.default_rng(157)
    pool, train = rng.normal(size=(65, 20)), rng.normal(size=(15, 20))
    frozen = lcmd_tp_select(pool, train, 32)
    current = lcmd_tp_v2(pool, train, 32)
    assert frozen.trace == current.trace


def test_hybrid_extends_k_without_changing_k3():
    rng = np.random.default_rng(157)
    predictions, latent = rng.normal(size=(10, 72, 6)), rng.normal(size=(95, 128))
    _, frozen = ensemble_uncertainty_select(predictions[:3], (1, 2), 32)
    np.testing.assert_allclose(frozen, population_qbc(predictions[:3], (1, 2)))
    for size in (3, 5, 10):
        result = hybrid_top25_v2(latent, predictions[:size], 23, (1, 2), 12)
        assert len(set(result["selected_pool_positions"])) == 12
        assert set(result["selected_pool_positions"]) <= set(result["shortlist_pool_positions"])
    with pytest.raises(ValueError):
        population_qbc(predictions[:1], (1, 2))


def test_latent_kernel_invariant_to_member_rotation_and_scale():
    rng = np.random.default_rng(157)
    first = rng.normal(size=(8, 4))
    rotation = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    np.testing.assert_allclose(latent_distances([first]), latent_distances([first, 10 * first @ rotation]), atol=1e-12)


def test_fixed_conditions_and_joint_selection():
    frame = pd.DataFrame({"canonical_smiles": ["C", "C", "CCO", "CCO"],
                          "PE/EA": ["100/0", "90/10", "70/30", "70/30"], "V/ul": [100, 100, 300, 100],
                          "Volume of loading solvent/ul": [200, 200, 300, 200],
                          "loading solvent": ["PE", "PE", "DCM", "PE"]})
    distance = fixed_chemical_distances(frame, 2)
    np.testing.assert_allclose(distance, distance.T)
    np.testing.assert_allclose(np.diag(distance), 0, atol=1e-12)
    assert distance[0, 1] > 0
    assert len(set(joint_coverage_select(distance, 2, 2, uncertainty=[0, 1]))) == 2


class IndependentRows(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(4, 6, dtype=torch.float64)

    def forward(self, atom, angle):
        return self.head(atom.features)


def test_batched_vjp_and_shared_sketch_match_row_oracle():
    model = IndependentRows()
    features = torch.arange(24, dtype=torch.float64).reshape(6, 4)
    positions = np.arange(6)

    def loader(size):
        for start in range(0, len(features), size):
            yield SimpleNamespace(features=features[start:start + size],
                                  canonical_position=torch.as_tensor(positions[start:start + size])), None

    key = (32, 1234)
    expected = extract_bank(model, loader(1), positions, maps=[key])[key]
    for engine in ("chunk", "batched_vjp"):
        actual = extract_bank(model, loader(3), positions, maps=[key], engine=engine, block_size=3)[key]
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(RuntimeError, match="canonical row order"):
        extract_bank(model, loader(1), positions[::-1], maps=[key])


def test_resume_cannot_reveal_a_different_valid_batch(tmp_path):
    import json

    from src.qgeognn_al.active_learning_v2.protocol import stable_hash
    from studies.active_learning.numerical_al_v2_20261127.run_cuda import verify_outgoing

    artifacts = tmp_path / "acquisition_artifacts"
    artifacts.mkdir()
    actual = [f"row-{i}" for i in range(32)]
    pd.DataFrame({"sample_id": actual}).to_csv(artifacts / "selected_next_batch.csv", index=False)
    contract = {"selected_ids_ordered_hash": stable_hash(actual)}
    (artifacts / "contract.json").write_text(json.dumps(contract))
    record = {"outgoing_ids": actual, "acquisition_contract_hash": stable_hash(contract)}
    verify_outgoing(tmp_path, record)
    with pytest.raises(RuntimeError, match="sealed ordered selection"):
        verify_outgoing(tmp_path, {**record, "outgoing_ids": actual[:-1] + ["row-32"]})


def test_l333_gradient_cache_binds_checkpoint_and_row_order(tmp_path, monkeypatch):
    from studies.active_learning.numerical_al_v2_20261127 import run_cuda

    context = SimpleNamespace(ids=lambda rows: [f"row-{row}" for row in rows], atom=(), angle=())
    monkeypatch.setattr(run_cuda.torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="GPU-a"))
    monkeypatch.setattr(run_cuda.runner, "loader_pair", lambda *unused: ((), ()))
    calls = []

    def extract(model, batches, positions, *, maps, **unused):
        calls.append(list(positions))
        return {maps[0]: np.zeros((len(positions), 2, maps[0][0]))}

    monkeypatch.setattr(run_cuda, "extract_bank", extract)
    mapping = (4, 11)
    for order, checkpoint, expected_cache in (
        ([1, 2], "same", False), ([1, 2], "same", True), ([2, 1], "same", False),
        ([1, 2], "another", False),
    ):
        array, reused, backend = run_cuda.current_gradient_bank(
            None, context, order, mapping, checkpoint, cache_root=tmp_path)
        assert array.shape == (2, 2, 4)
        assert reused == expected_cache
        assert backend == {"engine": "row"}
    assert calls == [[1, 2], [2, 1], [1, 2]]


def test_cuda_uuid_guard_rejects_a_different_physical_device(monkeypatch):
    from studies.active_learning.numerical_al_v2_20261127 import run_cuda

    monkeypatch.setattr(run_cuda.torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="abcd"))
    assert run_cuda.verified_cuda_uuid(0, "GPU-ABCD") == "abcd"
    with pytest.raises(RuntimeError, match="physical lease"):
        run_cuda.verified_cuda_uuid(0, "GPU-OTHER")


def test_gradient_probe_failure_returns_the_row_oracle(monkeypatch):
    from studies.active_learning.numerical_al_v2_20261127 import run_cuda

    context = SimpleNamespace(ids=lambda rows: list(map(str, rows)), atom=(), angle=())
    monkeypatch.setattr(run_cuda.torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="GPU-a"))
    monkeypatch.setattr(run_cuda.runner, "loader_pair", lambda *unused: ((), ()))
    engines = []

    def extract(model, batches, positions, *, maps, engine, **unused):
        engines.append(engine)
        return {maps[0]: np.full((len(positions), 2, maps[0][0]), 1.0 if engine == "row" else 2.0)}

    monkeypatch.setattr(run_cuda, "extract_bank", extract)
    proof = {"forward_rows": 4, "vjp_block_size": 4, "engine": "batched_vjp", "relative_frobenius_max": 1e-5}
    bank, reused, audit = run_cuda.current_gradient_bank(None, context, np.arange(33), (4, 11), "same", proof=proof)
    assert not reused
    np.testing.assert_array_equal(bank, np.ones((33, 2, 4)))
    assert engines == ["batched_vjp", "row", "row"]
    assert audit["engine"] == "row_fallback"


def test_interrupted_round_preserves_complete_fit_and_rejects_partial_fit(tmp_path):
    from studies.active_learning.numerical_al_v2_20261127.run_cuda import archive_unsealed_round

    output = tmp_path / "window"
    path = output / "round_01"
    fit_dir = path / "model"
    fit_dir.mkdir(parents=True)
    (fit_dir / "best.pt").write_bytes(b"best")
    with pytest.raises(RuntimeError, match="no complete fit receipt"):
        archive_unsealed_round(path, output)
    for name in ("predictions.csv.gz", "fit_audit.json", "history.csv", "timing.json"):
        (fit_dir / name).write_text(name)
    (path / "unsealed_note").write_text("interrupted work")
    archive_unsealed_round(path, output)
    assert (fit_dir / "best.pt").read_bytes() == b"best"
    assert not (path / "unsealed_note").exists()
    assert len(list((output / "interrupted").glob("*/unsealed_note"))) == 1


def test_new_gpu_continuation_preserves_scientific_contract(tmp_path):
    import json

    from studies.active_learning.numerical_al_v2_20261127.run_cuda import CONFIG, write_window_contract

    output = tmp_path / "window"
    output.mkdir()
    source = {
        "seed": 157, "method": "gradient_ivr32", "stage": "A", "budgets": [333, 365, 397, 429],
        "source_round_hash": "original", "source_checkpoint_sha256": "same",
        "protocol_sha256": "protocol", "cuda_environment": {"torch": "same"}, "gpu": "RTX",
        "gpu_uuid": "original", "training": {}, "test_label_access_count": 0,
        "study_source_sha256": dict.fromkeys(
            ("states.py", "emcm.py", "gradients.py", "posterior.py", "numerical_selectors.py"), "matching"),
    }
    hardware = tmp_path / "parity.json"
    hardware.write_text(json.dumps({
        "status": "PASS", "gpu": "RTX", "packages": {"torch": "same"},
        "passed_seeds": CONFIG["stage_a"]["seeds"], "test_truth_access_count": 0,
    }))
    write_window_contract(output, source)
    write_window_contract(output, {**source, "gpu_uuid": "replacement"}, hardware)
    assert json.loads((output / "run_contract.json").read_text()) == source
    assert len(list((output / "continuation_receipts").glob("*.json"))) == 1
    with pytest.raises(RuntimeError, match="scientific contract"):
        write_window_contract(output, {**source, "method": "emcm_mse32"}, hardware)
