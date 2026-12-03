import numpy as np
import pandas as pd
import pytest

from studies.active_learning.numerical_al_v4_method_improvement_20261202.history import (
    count_pairs, coverage_values, prediction_span_percentile, strict_pair_index,
)
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import geometry_pairs


def test_precomputed_strict_pairs_equal_archived_definition():
    frame = pd.DataFrame({
        "canonical_smiles": ["C", "C", "C", "C", "C", "CO", "C"],
        "CAS": ["cas"] * 7, "column_specs": ["4g"] * 7, "Purity": [99] * 7,
        "Density g/ml": [1, 1, 1, 1, 1, 1, np.nan],
        "EA_fraction": [.1, .3, .1, .3, .5, .1, .3],
        "V/ul": [1, 1, 2, 1, 1, 1, 1],
        "Volume of loading solvent/ul": [3] * 7,
        "Flow mL/min": [1] * 7, "loading solvent": ["PE"] * 7,
    })
    labeled = np.array([0, 1])
    chosen = np.array([2, 3, 4, 5, 6])
    actual = count_pairs(strict_pair_index(frame), labeled, chosen, len(frame))
    expected = geometry_pairs(frame, labeled, chosen)
    assert {row["axis"]: row for row in actual} == {row["axis"]: row for row in expected}
    ea = next(row for row in actual if row["axis"] == "EA_fraction")
    assert ea == {"axis": "EA_fraction", "batch_internal_pairs": 1, "batch_to_L_pairs": 3, "rows_with_pair": 2}


def test_radius_reduction_uses_all_reference_rows_and_before_for_chosen():
    before = np.array([3., 5., 6.])
    distance_to_selected = np.array([[1., 4.], [2., 1.], [7., 8.]])
    metrics = coverage_values(before, distance_to_selected, np.array([0, 2]), "chemical")
    assert metrics["chemical_mean_reduction_fraction"] == pytest.approx(1 - 8 / 14)
    assert metrics["chemical_selected_nearest_L_mean"] == 4.5
    assert metrics["chemical_max_reduction_fraction"] == 0


def test_prediction_span_records_crossings_separately_from_absolute_span():
    q10_and_q90 = np.array([[1., 3., 0., 0.], [5., 1., 0., 2.], [1., 3., 0., 0.]])
    ranked, crossed = prediction_span_percentile(q10_and_q90, np.array([2., 2.]))
    np.testing.assert_array_equal(ranked, [0.5, 1.0, 0.5])
    np.testing.assert_array_equal(crossed, [False, True, False])
