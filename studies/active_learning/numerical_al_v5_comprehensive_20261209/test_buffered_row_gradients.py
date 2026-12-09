from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from studies.active_learning.numerical_al_v2_20261127.gradients import extract_bank
from studies.active_learning.numerical_al_v5_comprehensive_20261209.buffered_row_gradients import (
    buffered_row_gradients, singleton_batches,
)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.arange(18, dtype=torch.float32).reshape(3, 6))
        self.bias = nn.Parameter(torch.tensor([1., 0., 1., -1., 0., -1.]))
        self.unused = nn.Parameter(torch.ones(3))

    def forward(self, atom, angle):
        return torch.clamp(torch.relu((atom.x + angle.x) @ self.weight + self.bias), max=1e8)


def rows():
    for i, value in enumerate((-2., -1., 0., 1., 2.)):
        yield (SimpleNamespace(x=torch.full((1, 3), value * 2), canonical_position=torch.tensor([i])),
               SimpleNamespace(x=torch.full((1, 3), -value)))


@pytest.mark.parametrize("stage", [False, True])
def test_buffer_matches_exact_sketches_and_gradients_for_distinct_outputs(monkeypatch, stage):
    from studies.active_learning.numerical_al_v5_comprehensive_20261209 import buffered_row_gradients as buffered

    def loader_pair(atom, angle, indices, batch_size):
        assert batch_size == 1
        a, b = zip(*rows())
        return iter(a), iter(b)

    monkeypatch.setattr(buffered.runner, "loader_pair", loader_pair)
    model = ToyModel()
    maps = ((4, 157), (8, 887))
    order = list(range(5))
    result = buffered_row_gradients(model, singleton_batches(None, None, order, stage=stage), order, maps=maps)
    oracle = extract_bank(model, rows(), order, maps=maps)
    assert set(result) == set(oracle)
    for key in maps:
        assert result[key].shape == (5, 2, key[0])
        assert result[key].dtype == oracle[key].dtype == np.float32
        assert result[key].tobytes() == oracle[key].tobytes()


def test_refuses_misordered_or_incomplete_singletons():
    model = ToyModel()
    with pytest.raises(ValueError, match="canonical row"):
        buffered_row_gradients(model, rows(), [1, 0, 2, 3, 4], maps=((4, 157),))
    with pytest.raises(ValueError, match="shorter"):
        buffered_row_gradients(model, list(rows())[:-1], list(range(5)), maps=((4, 157),))
