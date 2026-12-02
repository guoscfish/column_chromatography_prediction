import numpy as np
import pandas as pd
import pytest

from studies.active_learning.numerical_al_v2_20261127.numerical_selectors import (
    fixed_chemical_distances,
    joint_coverage_select,
)
from studies.active_learning.numerical_al_v3_long_horizon_20261129.fixed_chemical import (
    fixed_chemical_matrix,
    read_chemical_metadata,
    select_fixed_chemical,
)


@pytest.fixture
def frame():
    return pd.DataFrame({
        "sample_id": list("abcdef"),
        "canonical_smiles": ["CC", "CC", "CCC", "CCO", "c1ccccc1", "O"],
        "PE/EA": ["9/1", "9/1", "8/2", "7/3", "0/1", "10/0"],
        "V/ul": [100.0, 100.0, 110.0, 200.0, 300.0, 1.0],
        "Volume of loading solvent/ul": [100.0, 100.0, 101.0, 100.0, 300.0, 4.0],
        "loading solvent": ["pe", " PE ", "pe", "ea", "ea", None],
        "V1_ml": [np.nan] * 6,
        "V2_ml": [np.nan] * 6,
    }, index=[81, 70, 12, 67, 15, 85])


def test_exact_v2_selection_and_canonical_mapping(frame):
    labeled, pool = [0, 3], [4, 2, 1, 5]
    ordered = frame.iloc[labeled + pool]
    expected = fixed_chemical_distances(ordered, len(labeled))
    assert np.array_equal(fixed_chemical_matrix(frame, labeled, pool), expected)
    expected_positions = joint_coverage_select(expected, len(labeled), 3)
    positions = select_fixed_chemical(frame, labeled, pool, 3)
    assert np.array_equal(positions, expected_positions)
    assert len(set(np.asarray(pool)[positions])) == 3
    poisoned = frame.assign(V1_ml=1e30, V2_ml=-1e30, latent="unavailable")
    assert np.array_equal(select_fixed_chemical(poisoned, labeled, pool, 3), positions)


def test_identical_geometry_deterministically_exhausts_pool_in_order(frame):
    identical = pd.concat([frame.iloc[[0]]] * 4, ignore_index=True)
    identical["sample_id"] = list("lmno")
    assert np.array_equal(fixed_chemical_matrix(identical, [2], [3, 0, 1]), np.zeros((4, 4)))
    assert select_fixed_chemical(identical, [2], [3, 0, 1], 3).tolist() == [0, 1, 2]


def test_repeated_and_near_degenerate_features_remain_finite(frame):
    frame.loc[70, "V/ul"] = 100.000001
    distance = fixed_chemical_matrix(frame, [0, 1, 4], [3, 5, 2], scale_count=2)
    assert np.isfinite(distance).all()
    np.testing.assert_allclose(distance, distance.T, atol=1e-12)
    np.testing.assert_allclose(distance.diagonal(), 0, atol=1e-12)
    assert not np.allclose(distance, fixed_chemical_matrix(frame, [0, 1, 4], [3, 5, 2]))


@pytest.mark.parametrize("labeled,pool", [([0], [0, 1]), ([0], [2, 2]), ([0], [-1]), ([0.0], [1])])
def test_reject_illegal_row_indices(frame, labeled, pool):
    with pytest.raises(ValueError):
        fixed_chemical_matrix(frame, labeled, pool)


def test_reject_duplicate_sample_identity_and_invalid_condition(frame):
    duplicate = frame.copy()
    duplicate.loc[70, "sample_id"] = "a"
    with pytest.raises(ValueError, match="identity"):
        fixed_chemical_matrix(duplicate, [0], [1])
    bad_ratio = frame.copy()
    bad_ratio.loc[70, "PE/EA"] = "nan/1"
    with pytest.raises(ValueError, match="finite"):
        fixed_chemical_matrix(bad_ratio, [0], [1])


def test_chemical_csv_whitelists_metadata(frame, tmp_path):
    source = tmp_path / "canonical.csv"
    frame.to_csv(source, index=False)
    loaded = read_chemical_metadata(source)
    assert list(loaded.sample_id) == list(frame.sample_id)
    assert set(loaded.columns) == set(frame.columns) - {"V1_ml", "V2_ml"}
