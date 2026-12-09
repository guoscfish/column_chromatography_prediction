import numpy as np
import pandas as pd

from research.numerical_al_v5_training_dynamics_20261208.condition_contrast_ivr import (
    _build_target, select_condition_contrast_ivr,
)


def test_current_pool_contrasts_and_direct_posterior():
    conditions = pd.DataFrame({
        "canonical_smiles": ["m"] * 5, "CAS": ["a"] * 5, "column_specs": ["4g"] * 5,
        "Purity": [99] * 5, "Density g/ml": [1] * 5, "loading solvent": ["DCM"] * 5,
        "Volume of loading solvent/ul": [20] * 5, "Flow mL/min": [8] * 5,
        "EA_fraction": [.3, .2, .4, .2, .7], "V/ul": [1, 2, 1, 1, 1],
        "sample_id": ["L", "U1", "U2", "U3", "outside"],
    })
    labeled, pool = np.array([0]), np.array([3, 1, 2])
    bank = np.random.default_rng(47).normal(size=(4, 2, 5))
    result = select_condition_contrast_ivr(bank, labeled, pool, conditions, batch_size=2)
    selected = result["selected_candidate_positions"]
    target, weights, support = _build_target(bank[1:], pool, conditions)
    for axis in ("EA_fraction", "V/ul"):
        assert support[axis]["reference_blocks"] == 1
        assert support[axis]["unique_candidate_rows_in_pairs"] == 2
    assert result["selected_canonical_indices"] == pool[selected].tolist()
    assert len(set(selected)) == 2
    assert result["audit"]["reference_previously_acquired_rows"] == 0
    precision = np.eye(5)
    for row in [0] + [1 + position for position in selected]:
        precision += bank[row].T @ bank[row]
    moment = np.einsum("n,ned,nef->df", weights, target, target) / 2
    expected = np.trace(np.linalg.solve(precision, moment))
    np.testing.assert_allclose(result["audit"]["final_risk"], expected, rtol=1e-12)
    changed = conditions.copy()
    changed.loc[[0, 4], ["EA_fraction", "V/ul"]] += 500
    alternative = select_condition_contrast_ivr(bank, labeled, pool, changed, batch_size=2)
    np.testing.assert_array_equal(alternative["initial_scores"], result["initial_scores"])
    assert selected == alternative["selected_candidate_positions"]
    np.testing.assert_allclose(
        [np.mean(np.sum(target[-i] ** 2, axis=-1)) for i in (1, 2)],
        np.mean(np.sum(bank[1:] ** 2, axis=-1)),
    )
    capped = select_condition_contrast_ivr(bank, labeled, pool, conditions, batch_size=2, max_trace_scale=.1)
    components = capped["audit"]["reference_components"]
    assert components["current_u"]["used_trace_gain_factor"] == 1
    assert capped["audit"]["max_trace_scale"] == .1
    for axis in ("EA_fraction", "V/ul"):
        assert components[axis]["used_trace_gain_factor"] == .1
        assert components[axis]["weight"] == .25
        assert components[axis]["scaled_trace"] < components["current_u"]["scaled_trace"]
    assert sum(item["effective_fraction_of_weighted_prior_trace"] for item in components.values()) == 1
