import numpy as np
import pandas as pd
import pytest

from studies.active_learning.numerical_al_v3_long_horizon_20261129.analyze_mechanisms import ensemble_quality, radii
from studies.active_learning.numerical_al_v3_long_horizon_20261129.summarize import SCORE, matched_auc


def test_auc_counts_rebounds_and_refuses_missing_budgets():
    points = pd.DataFrame({"active_labels": [333, 365, 397], SCORE: [0.8, 0.4, 0.6]})
    assert matched_auc(points, 333, 397) == pytest.approx(0.55)
    assert matched_auc(points.iloc[[0, 2]], 333, 397) is None


def test_nearest_center_gains_use_one_reference_set():
    assert radii(np.array([1.0, 3.0]), np.array([0.0, 2.0])) == pytest.approx({
        "mean_nearest_labeled": 2.0, "p90_nearest_labeled": 2.8,
        "max_nearest_labeled": 3.0, "mean_reduction_fraction": 0.5, "max_reduction_fraction": 1 / 3,
    })


def test_three_collinear_members_rank_one_and_zero_spread_rank_zero():
    truth = np.zeros((4, 2))
    identical = np.zeros((3, 4, 6))
    assert ensemble_quality(identical, truth)["numerical_rank"] == 0
    varied = identical.copy()
    for member in range(3):
        varied[member, :, [1, 4]] = member * np.arange(4)
    result = ensemble_quality(varied, truth)
    assert result["numerical_rank"] == 1
    assert result["effective_rank"] == pytest.approx(1.0)
