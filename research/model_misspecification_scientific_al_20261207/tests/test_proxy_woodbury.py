"""Check joint risk and posterior mean against the direct precision solve."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from common_state_proxy import batch_update, posterior


def test_batch_update_matches_direct_precision_and_is_order_invariant():
    rng = np.random.default_rng(71)
    bank = rng.normal(size=(9, 2, 7))
    batch = bank[[4, 6, 8]]
    ref = rng.normal(size=(5, 2, 7))
    residual = rng.normal(size=(3, 2))
    before, gain, update = batch_update(posterior(bank, 4), batch, ref, residual)

    L, B, T = (block.reshape(-1, 7) for block in (bank[:4], batch, ref))
    precision = np.eye(7) + L.T @ L
    expected_before = np.einsum("ij,ji->", T, np.linalg.solve(precision, T.T)) / len(T)
    updated_precision = precision + B.T @ B
    expected_after = np.einsum("ij,ji->", T, np.linalg.solve(updated_precision, T.T)) / len(T)
    expected_update = T @ np.linalg.solve(updated_precision, B.T @ residual.ravel())
    np.testing.assert_allclose([before, gain], [expected_before, expected_before-expected_after])
    np.testing.assert_allclose(update.ravel(), expected_update)

    reordered = [1, 0, 2]
    prior = posterior(bank, 4)
    reordered_before, reordered_gain, reordered_update = batch_update(prior, batch[reordered], ref, residual[reordered])
    np.testing.assert_allclose([before, gain], [reordered_before, reordered_gain])
    np.testing.assert_allclose(update, reordered_update)
