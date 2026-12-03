import pandas as pd
import pytest

from studies.active_learning.numerical_al_v4_method_improvement_20261202.summarize_v4 import standalone_costs, summaries


def test_shared_gradient_is_charged_to_both_standalone_runs():
    table = pd.DataFrame({
        "gradient_key": ["state1", "state1", ""],
        "gradient_bank_seconds": [300.0, 0.1, 0.0],
        "gradient_cache_reused": [False, True, False],
        "gradient_extractions": [1, 0, 0],
        "pipeline_seconds": [334.0, 335.1 - 300.0, 34.0],
    })
    result = standalone_costs(table)
    assert result.standalone_pipeline_seconds.tolist() == pytest.approx([334.0, 335.0, 34.0])
    assert result.pipeline_seconds.tolist() == table.pipeline_seconds.tolist()


def test_paired_auc_uses_real_curve_and_requires_same_bounds():
    rows = []
    for method, values in (("fixed_ivr", [0.8, 0.5, 0.6]), ("current_ivr", [0.8, 0.7, 0.4])):
        for budget, score in zip([333, 365, 397], values):
            rows.append({"phase": "A", "origin": "common", "method": method, "seed": 157,
                         "budget": budget, "combined_normalized_rmse": score,
                         "pipeline_seconds": 1.0, "standalone_pipeline_seconds": 1.0})
    raw = pd.DataFrame(rows)
    _, paired = summaries(raw)
    assert paired.iloc[0].aulc == pytest.approx(.6)
    assert paired.iloc[0].control_aulc == pytest.approx(.65)
    assert paired.iloc[0].endpoint_nrmse == pytest.approx(.6)
    _, incomplete = summaries(raw.iloc[:-1])
    assert incomplete.empty
