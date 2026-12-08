"""Tests for fixed-origin Track A replication and score provenance."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from research.scientific_active_learning_agent_20261207.track_a_numerical import candidate_confirmation as worker


def test_confirmation_anchors_use_n0_early_and_original_historical_handoff_late():
    args = SimpleNamespace(n0=Path("/study"), task_b=Path("/task_b"))
    assert worker.endpoints(args, 887, 333) == (
        Path("/study/trajectories/N0-887/round_00"), Path("/study/trajectories/N0-887/round_01"),
    )
    assert worker.endpoints(args, 887, 525) == (
        Path("/task_b/rounds/handoff_ivr-887/round_06"), Path("/task_b/rounds/handoff_ivr-887/round_07"),
    )
    assert worker.SEEDS == (887, 2357, 6101, 12203)


def test_screen_requires_original_code_order_and_zero_hidden_labels():
    seed, budget = 887, 333
    pool = np.arange(333, 397)
    partition = pd.DataFrame({"sample_id": [f"row-{idx}" for idx in range(500)]})
    positions = pool[:32][::-1]
    source = {"fit": {"checkpoint_sha256": "source"}}
    binding = {"source_fit": "receipt"}
    record = {
        "worker_sha256": worker.sha256_file(Path(worker.__file__)), "source_code": worker.source_code_hashes(),
        "origin": worker.ORIGINS[budget], "inputs_sha256": binding,
        "screen": {
            "seed": seed, "budget": budget, "checkpoint_sha256": "source",
            "current_U_labels_read": 0, "test_labels_read": 0, "training_fits": 0, "known_L_labels_read": budget,
            "pool_rows": len(pool), "ordered_pool_sha256": worker.stable_hash(pool.tolist()),
            "methods": [{"method": worker.METHOD, "positions": positions.tolist()}],
        },
    }
    picked, ids = worker._screen_choice(record, seed, budget, source, binding, pool, partition)
    np.testing.assert_array_equal(picked, positions)
    assert ids == partition.iloc[positions].sample_id.tolist()
    for key, value in (("current_U_labels_read", 1), ("test_labels_read", 1), ("ordered_pool_sha256", "other")):
        corrupt = deepcopy(record)
        corrupt["screen"][key] = value
        with pytest.raises(RuntimeError, match="Frozen screen differs"):
            worker._screen_choice(corrupt, seed, budget, source, binding, pool, partition)
    corrupt = deepcopy(record)
    corrupt["screen"]["methods"][0]["positions"][0] = 400
    with pytest.raises(RuntimeError, match="outside"):
        worker._screen_choice(corrupt, seed, budget, source, binding, pool, partition)
