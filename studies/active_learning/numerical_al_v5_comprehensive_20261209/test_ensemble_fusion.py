"""Regression tests for unchanged K3 and exact higher-K conditioning/fusion."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.qgeognn_al.active_learning_v2.coverage import coreset_tp_select
from src.qgeognn_al.active_learning_v2.sequential_acquisition import v2_hybrid_select_current

from studies.active_learning.numerical_al_v2_20261127.numerical_selectors import joint_coverage_select
from studies.active_learning.numerical_al_v4_method_improvement_20261202.facility import select_latent_facility
from studies.active_learning.numerical_al_v4_method_improvement_20261202.fusion import build_fusion_geometry, fusion_distances
from studies.active_learning.numerical_al_v5_comprehensive_20261209.ensemble import select_committee
from studies.active_learning.numerical_al_v5_comprehensive_20261209.representation_fusion import diagnostic_grid, select_fusion_arm


def test_k3_hybrid_exact_legacy_output_with_ties():
    rng = np.random.default_rng(157)
    latent = rng.normal(size=(91, 128))
    prediction = rng.normal(size=(3, 71, 6))
    prediction[:, :2] = prediction[:, :1]
    legacy = v2_hybrid_select_current(latent, prediction, 20, (2.8, 7.2), 12)
    new = select_committee("hybrid", prediction, [2.8, 7.2], latent=latent,
                           labeled_count=20, batch_size=12)
    np.testing.assert_array_equal(new["selected_candidate_positions"], legacy["selected_pool_positions"])
    np.testing.assert_array_equal(new["initial_scores"], legacy["uncertainty_scores"])


def direct_ivr(q50, selected):
    """Independent k×k Cholesky-free risk evaluation for a fixed prefix."""
    k, n, e = q50.shape
    factors = (q50 - q50.mean(axis=0, keepdims=True)).reshape(k, n * e).T / np.sqrt(k - 1)
    risk_moment = (factors.T @ factors) / (n * e)
    chosen = factors[[e * row + j for row in selected for j in range(e)]]
    return float(np.trace(np.linalg.solve(np.eye(k) + chosen.T @ chosen, risk_moment)))


@pytest.mark.parametrize("count", [3, 5, 10])
def test_ensemble_ivr_exact_direct_risk_and_greedy(count):
    rng = np.random.default_rng(887)
    prediction = rng.normal(size=(count, 41, 6))
    q50 = prediction[..., [1, 4]] / np.array([3.2, 8.8])
    result = select_committee("ensemble_ivr", prediction, [3.2, 8.8], batch_size=12)
    assert result["audit"]["factor_diagnostics"]["numerical_rank"] == count - 1
    selected = []
    for member in result["selected_candidate_positions"]:
        losses = {row: direct_ivr(q50, selected + [row]) for row in range(41) if row not in selected}
        assert member == min(losses, key=losses.get)
        selected.append(member)
    assert result["audit"]["initial_risk"] == pytest.approx(direct_ivr(q50, []), rel=1e-13)
    assert result["audit"]["final_risk"] == pytest.approx(direct_ivr(q50, selected), rel=1e-13)


def test_fusion_native_endpoints_and_mixture_scale():
    rng = np.random.default_rng(2357)
    indices = rng.permutation(12)
    labeled, pool = indices[:4], indices[4:]
    latent = rng.normal(size=(12, 128))
    latent[3] = latent[1]
    frame = pd.DataFrame({
        "sample_id": [f"sample_{row}" for row in range(12)],
        "canonical_smiles": ["CCO", "CC", "CCN"] * 4,
        "PE/EA": ["10/1", "5/1", "2/1", "1/1"] * 3,
        "V/ul": [30.0, 50.0, 70.0, 100.0, 130.0, 150.0] * 2,
        "Volume of loading solvent/ul": [200.0, 300.0, 400.0, 500.0] * 3,
        "loading solvent": ["DCM", "PE"] * 6,
    })
    result = diagnostic_grid(frame, latent, labeled, pool, 3)
    assert len(result) == 10
    geometry = build_fusion_geometry(frame, latent, labeled, pool)
    for alpha in (.25, .50, .75):
        distance = alpha * geometry.latent_distances / geometry.latent_scale + (
            1 - alpha) * geometry.chemical_distances / geometry.chemical_scale
        np.testing.assert_allclose(fusion_distances(geometry, alpha), distance, atol=1e-14, rtol=1e-14)
        np.testing.assert_array_equal(result["coreset", alpha].selected_pool_positions,
                                      joint_coverage_select(distance, len(labeled), 3))
    np.testing.assert_array_equal(result["coreset", 1].selected_pool_positions,
                                  coreset_tp_select(latent[len(labeled):], latent[:len(labeled)], 3))
    np.testing.assert_array_equal(result["coreset", 0].selected_pool_positions,
                                  joint_coverage_select(geometry.chemical_distances, len(labeled), 3))
    np.testing.assert_array_equal(
        select_fusion_arm("latent_facility", frame, latent, labeled, pool, 3).selected_pool_positions,
        select_latent_facility(latent, labeled, pool, 3).selected_pool_positions,
    )
    for method, alpha in (("fusion_coreset_075", .75), ("fusion_coreset_050", .5)):
        np.testing.assert_array_equal(select_fusion_arm(method, frame, latent, labeled, pool, 3).selected_pool_positions,
                                      result["coreset", alpha].selected_pool_positions)


def test_both_larger_hybrids_change_only_uncertainty_prefix():
    rng = np.random.default_rng(6101)
    prediction = rng.normal(size=(10, 71, 6))
    latent = rng.normal(size=(91, 128))
    scales = (3.7, 9.55)
    for k in (5, 10):
        score = np.linalg.norm(np.std(prediction[:k, :, [1, 4]], axis=0) / scales, axis=1)
        shortlist = np.argsort(-score, kind="stable")[:18]
        local = coreset_tp_select(latent[20 + shortlist], latent[:20], 12)
        result = select_committee("hybrid", prediction[:k], scales, latent=latent, labeled_count=20, batch_size=12)
        np.testing.assert_array_equal(result["initial_scores"], score)
        np.testing.assert_array_equal(result["selected_candidate_positions"], shortlist[local])


def test_nested_cache_reuse_requires_identical_ordered_state(tmp_path, monkeypatch):
    from src.qgeognn_al.active_learning_v2.benchmark_protocol import initialization_seed
    from src.qgeognn_al.active_learning_v2.protocol import ids_hash
    from src.qgeognn_al.artifacts import sha256_file
    from src.qgeognn_al.training.predictor import atomic_json
    from studies.active_learning.numerical_al_v5_comprehensive_20261209 import ensemble

    trained = []

    class Context:
        seed = 157
        roles = {"validation": np.array([20, 21]), "test": np.array([22])}
        context_contract = {"example": True}

        @staticmethod
        def ids(rows):
            return [str(i) for i in rows]

        @staticmethod
        def training_config(member):
            return {"member": member, "RNG": 105 + member}

        def fit(self, *, method, round_index, member, labeled_indices, labeled_truth, prediction_indices, runtime):
            if method != "v5_nested_committee" or round_index != 0:
                raise ValueError("Wrong original training entry")
            trained.append(member)
            runtime.mkdir(parents=True, exist_ok=True)
            checkpoint = runtime / "best.pt"
            prediction = runtime / "predictions.csv.gz"
            checkpoint.write_text(str(member))
            prediction.write_text(str(list(prediction_indices)))
            atomic_json(runtime / "fit_audit.json", {
                "train_ids_hash": ids_hash(self.ids(labeled_indices)),
                "train_rows": len(labeled_indices), "validation_ids_hash": ids_hash(self.ids(self.roles["validation"])),
                "initialization_seed": initialization_seed(self.seed, member),
                "checkpoint_sha256": sha256_file(checkpoint), "checkpoint_state_hash": "tensor",
                "prediction_sha256": sha256_file(prediction), "prediction_rows": len(prediction_indices),
                "test_labels_used_for_fit_or_checkpoint_selection": 0,
                "test_graph_label_state": "zero_sentinel", "model_variant": "qgeognn_v2", "training_seconds": 1.0,
            })
            for name in ("history.csv", "timing.json"):
                (runtime / name).touch()

    monkeypatch.setattr(ensemble, "load_model", lambda p, _: float(p.read_text()))
    monkeypatch.setattr(ensemble.cuda, "predict", lambda model, _ctx, rows: np.repeat((model + rows)[:, None], 6, axis=1))
    checkpoint = tmp_path / "main.pt"
    checkpoint.write_text("0")
    cache = tmp_path / "cache"
    common = {
        "context": Context(), "round_index": 0, "labeled": np.arange(4),
        "pool": np.arange(4, 20), "truth": np.zeros((4, 2)), "main_checkpoint": checkpoint,
        "main_fit": {"checkpoint_sha256": sha256_file(checkpoint), "checkpoint_state_hash": "tensor"},
        "cache_root": cache, "device_binding": {"gpu_uuid": "GPU-registered", "hardware_parity_sha256": "qualified"},
    }
    small = ensemble.capture_committee(**common, member_count=3)
    big = ensemble.capture_committee(**common, member_count=10)
    medium = ensemble.capture_committee(**common, member_count=5)
    assert trained == list(range(1, 10))
    np.testing.assert_array_equal(small["pool_predictions"], big["pool_predictions"][:3])
    np.testing.assert_array_equal(medium["validation_predictions"], big["validation_predictions"][:5])
    assert all(m["reused"] for m in medium["member_receipts"])
    moved = ensemble.capture_committee(**{**common, "pool": common["pool"][::-1]}, member_count=3)
    assert trained[-2:] == [1, 2]
    assert moved["state_sha256"] != small["state_sha256"]
    with pytest.raises(ValueError, match="test role sealed"):
        ensemble.capture_committee(**{**common, "pool": np.r_[common["pool"], 22]}, member_count=3)
