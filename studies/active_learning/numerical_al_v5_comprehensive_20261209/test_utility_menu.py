import numpy as np
import pandas as pd

from studies.active_learning.numerical_al_v5_comprehensive_20261209.utility_menu import _risk_function, _strict_batch


def test_menu_value_matches_full_precision_in_both_endpoints():
    bank = np.random.default_rng(365).normal(size=(44, 2, 8))
    n = 7
    batch = np.arange(1, 33)
    gain, initial = _risk_function(bank, n)
    l = bank[:n].reshape(-1, 8)
    u = bank[n:].reshape(-1, 8)
    b = bank[n:][batch].reshape(-1, 8)
    precision = np.eye(8) + l.T @ l
    moment = u.T @ u / len(u)
    np.testing.assert_allclose(initial, np.trace(np.linalg.solve(precision, moment)), rtol=1e-12)
    np.testing.assert_allclose(initial - gain(batch),
                               np.trace(np.linalg.solve(precision + b.T @ b, moment)), rtol=1e-12)


def test_strict_menu_uses_only_current_public_rows():
    n = 39
    public = pd.DataFrame({
        "canonical_smiles": ["CC"] + ["CCC"] * 36 + ["CC", "CC"],
        "CAS": ["same"] * n, "column_specs": ["4g"] * n, "Purity": [99] * n,
        "Density g/ml": [1] * n, "loading solvent": ["DCM"] * n,
        "Volume of loading solvent/ul": [20] * n, "Flow mL/min": [8] * n, "V/ul": [1] * n,
        "EA_fraction": [.1] + [.2] * 36 + [.3, .5], "V1_ml": [0] * n,
    })
    labeled, pool = np.array([0]), np.arange(1, n - 1)
    scores = np.linspace(2., 1., len(pool))
    picked, audit = _strict_batch(public, labeled, pool, "EA_fraction", scores)
    assert picked[0] == len(pool) - 1
    assert audit["available_l_u_pairs"] == 1
    assert audit["available_u_u_pairs"] == 0
    changed = public.copy()
    changed.loc[n - 1, "EA_fraction"] = .4
    changed["V1_ml"] = np.arange(n)
    actual = _strict_batch(changed, labeled, pool, "EA_fraction", scores)
    assert actual == (picked, audit)
