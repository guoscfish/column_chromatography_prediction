import numpy as np
import pandas as pd
import pytest

from src.qgeognn_al.active_learning_v2.coverage import coreset_tp_select
from studies.active_learning.numerical_al_v3_long_horizon_20261129.fixed_chemical import (
    fixed_chemical_matrix,
    select_fixed_chemical,
)
from studies.active_learning.numerical_al_v4_method_improvement_20261202.facility import (
    select_facility,
    select_latent_facility,
)
from studies.active_learning.numerical_al_v4_method_improvement_20261202.fusion import (
    build_fusion_geometry,
    fusion_distances,
    select_from_fusion_geometry,
    select_fusion,
)


@pytest.fixture
def state():
    frame = pd.DataFrame({
        "sample_id": list("abcdef"),
        "canonical_smiles": ["CC", "CC", "CCC", "CCO", "c1ccccc1", "O"],
        "PE/EA": ["9/1", "9/1", "8/2", "7/3", "0/1", "10/0"],
        "V/ul": [100.0, 100.0, 110.0, 200.0, 300.0, 1.0],
        "Volume of loading solvent/ul": [100.0, 100.0, 101.0, 100.0, 300.0, 4.0],
        "loading solvent": ["pe", " PE ", "pe", "ea", "ea", None],
        "V1_ml": [np.nan] * 6,
        "V2_ml": [np.nan] * 6,
    }, index=[81, 70, 12, 67, 15, 85])
    labeled, pool = [0, 3], [4, 2, 1, 5]
    latent = np.array([[1, 2], [3, 4], [5, 1], [0, 2], [1, 2], [3, 1]], dtype=np.float32)
    return frame, latent, labeled, pool


def test_kcenter_pure_endpoints_exactly_reproduce_existing_selectors(state):
    frame, latent, labeled, pool = state
    geometry = build_fusion_geometry(*state)
    chemical = select_from_fusion_geometry(geometry, 3, alpha=0, selector="coreset")
    latent_only = select_from_fusion_geometry(geometry, 3, alpha=1, selector="coreset")
    np.testing.assert_array_equal(chemical.selected_pool_positions, select_fixed_chemical(frame, labeled, pool, 3))
    np.testing.assert_array_equal(latent_only.selected_pool_positions, coreset_tp_select(latent[2:], latent[:2], 3))
    chemical_distance = fixed_chemical_matrix(frame, labeled, pool)
    latent_distance = np.square(latent[:, None, :] - latent[None, :, :]).sum(axis=-1)
    np.testing.assert_allclose(fusion_distances(geometry, 0), chemical_distance / chemical_distance.mean())
    np.testing.assert_allclose(fusion_distances(geometry, 1), latent_distance / latent_distance.mean())


def test_facility_pure_endpoints_match_under_fixed_reference(state):
    frame, latent, labeled, pool = state
    reference = [5, 3, 1, 4, 2]
    geometry = build_fusion_geometry(*state)
    latent_only = select_from_fusion_geometry(geometry, 4, alpha=1, selector="facility", reference_indices=reference)
    expected_latent = select_latent_facility(latent, labeled, pool, 4, reference)
    np.testing.assert_array_equal(latent_only.initial_scores, expected_latent.initial_scores)
    np.testing.assert_array_equal(latent_only.selected_pool_positions, expected_latent.selected_pool_positions)
    chemical = select_from_fusion_geometry(geometry, 4, alpha=0, selector="facility", reference_indices=reference)
    expected_distance = fixed_chemical_matrix(frame, labeled, pool)[[5, 1, 4, 2, 3]]
    expected_chemical = select_facility(expected_distance[:, :2], expected_distance[:, 2:], 4)
    np.testing.assert_allclose(chemical.initial_scores, expected_chemical.initial_scores, rtol=1e-15, atol=1e-15)
    np.testing.assert_array_equal(chemical.selected_pool_positions, expected_chemical.selected_pool_positions)


def test_fused_uniform_reference_prunes_existing_centers_and_keeps_batch(state):
    geometry = build_fusion_geometry(*state)
    for alpha in (0, 0.25, 0.5, 0.75, 1):
        current = select_from_fusion_geometry(geometry, 4, alpha=alpha, selector="facility")
        fixed = select_from_fusion_geometry(geometry, 4, alpha=alpha, selector="facility", reference_indices=[5, 3, 1, 4, 2])
        np.testing.assert_array_equal(fixed.selected_pool_positions, current.selected_pool_positions)
        np.testing.assert_array_equal(fixed.initial_scores, current.initial_scores * (4 / 5))


def test_fusion_scale_invariance_and_no_label_dependency(state):
    frame, latent, labeled, pool = state
    geometry = build_fusion_geometry(*state)
    scaled_latent = build_fusion_geometry(frame, latent * 2048, labeled, pool)
    for alpha in (0.25, 0.5, 0.75):
        original = fusion_distances(geometry, alpha)
        np.testing.assert_allclose(original, fusion_distances(scaled_latent, alpha), atol=2e-15)
        assert original.mean() == pytest.approx(1.0)
        for selector in ("coreset", "facility"):
            a = select_from_fusion_geometry(geometry, 4, alpha=alpha, selector=selector)
            b = select_from_fusion_geometry(scaled_latent, 4, alpha=alpha, selector=selector)
            np.testing.assert_array_equal(a.selected_pool_positions, b.selected_pool_positions)
            assert len(np.unique(a.selected_pool_positions)) == 4
    poisoned = frame.assign(V1_ml=1e100, V2_ml=-1e100)
    a = select_fusion(*state, 4, selector="facility", reference_indices=[4, 3, 5, 2, 1])
    b = select_fusion(poisoned, latent, labeled, pool, 4, selector="facility", reference_indices=[4, 3, 5, 2, 1])
    np.testing.assert_array_equal(a.initial_scores, b.initial_scores)
    np.testing.assert_array_equal(a.selected_pool_positions, b.selected_pool_positions)


def test_degenerate_geometry_has_positive_scales_and_reproducible_ties(state):
    frame, latent, labeled, pool = state
    same = pd.concat([frame.iloc[[0]]] * len(frame), ignore_index=True)
    same["sample_id"] = frame.sample_id.to_numpy()
    geometry = build_fusion_geometry(same, np.zeros_like(latent), labeled, pool)
    assert geometry.chemical_scale == geometry.latent_scale == 1.0
    for alpha in (0, 0.75, 1):
        np.testing.assert_array_equal(fusion_distances(geometry, alpha), np.zeros((6, 6)))
        for selector in ("coreset", "facility"):
            result = select_from_fusion_geometry(geometry, 4, alpha=alpha, selector=selector)
            np.testing.assert_array_equal(result.selected_pool_positions, np.arange(4))


@pytest.mark.parametrize("alpha", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_alpha_is_rejected(state, alpha):
    with pytest.raises(ValueError, match="alpha"):
        select_from_fusion_geometry(build_fusion_geometry(*state), 4, alpha=alpha)
