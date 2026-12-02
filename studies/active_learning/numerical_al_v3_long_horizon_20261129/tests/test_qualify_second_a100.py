import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import qualify_second_a100 as qualify


def results(offsets, failed=()):
    return [{"seed": seed, "seed_pass": seed not in failed, "refit_delta": {"combined_normalized_rmse": delta}}
            for seed, delta in zip(qualify.SEEDS, offsets, strict=True)]


def test_five_seed_gate_uses_mean_absolute_drift_and_requires_every_seed():
    config = qualify.read_json(qualify.parity.CONFIG_FILE)
    assert sha256_file(qualify.parity.CONFIG_FILE) == qualify.parity.CONFIG_SHA256
    assert qualify.decide(results([0.001, -0.002, 0.002, -0.003, 0.002]), config)[0] == "PASS"
    assert qualify.decide(results([0.003, -0.003, 0.004, -0.004, 0]), config)[0] == "NO_GO"
    assert qualify.decide(results([0, 0, 0, 0, 0], failed=(887,)), config)[0] == "NO_GO"
    with pytest.raises(RuntimeError, match="five frozen seeds"):
        qualify.decide(results([0, 0, 0, 0, 0])[:-1], config)


def test_best_checkpoint_must_match_its_own_actual_training_history():
    config = qualify.read_json(qualify.parity.CONFIG_FILE)
    history = pd.DataFrame({"epoch": [1, 2, 3], "validation_selection_score": [0.45, 0.4, 0.42]})
    receipt = {"best_epoch": 2, "epochs_run": 3, "best_validation_combined_normalized_rmse": 0.4}
    assert qualify.passes_history({"combined_normalized_rmse": 0.4}, receipt, history, config)[0]
    assert not qualify.passes_history({"combined_normalized_rmse": 0.40001}, receipt, history, config)[0]
    assert not qualify.passes_history({"combined_normalized_rmse": 0.4}, {**receipt, "best_epoch": 1}, history, config)[0]


def test_reference_fit_binds_arrays_to_ordered_validated_state(tmp_path):
    def ids(rows):
        return [f"sample-{position}" for position in rows]

    labeled, pool, validation = np.array([0, 1]), np.array([2, 3]), np.array([4, 5])
    context = SimpleNamespace(roles={"validation": validation}, ids=ids)
    identity = {"method": "random", "seed": 157, "round": 11, "active_labels": 685, "test_truth_access_count": 0}
    fit = {"initialization_hash": "initial", "initialization_seed": 24,
           "train_ids_hash": ids_hash(ids(labeled)), "validation_ids_hash": ids_hash(ids(validation)),
           "test_labels_used_for_fit_or_checkpoint_selection": 0, "test_graph_label_state": "zero_sentinel"}
    files = {}
    for name, values in (("labeled_indices", labeled), ("unlabeled_indices", pool),
                         ("validation_indices", validation)):
        name = f"{name}.npy"
        np.save(tmp_path / name, values, allow_pickle=False)
        files[name] = sha256_file(tmp_path / name)
    record = {**identity, "fit": fit, "files": files, "reused_stage_a": False,
              "labeled_ids_hash": stable_hash(ids(labeled)), "pool_ids_hash": stable_hash(ids(pool))}
    (tmp_path / "fit_receipt.json").write_text(json.dumps(record))
    assert qualify.checked_fit(tmp_path, identity, context, labeled, pool, fit)[1] == record
    with pytest.raises(RuntimeError, match="round state differs"):
        qualify.checked_fit(tmp_path, identity, context, labeled[::-1], pool, fit)
    with pytest.raises(RuntimeError, match="fit provenance differs"):
        qualify.checked_fit(tmp_path, identity, context, labeled, pool, {**fit, "initialization_seed": 25})


def test_preflight_rejects_original_physical_gpu_before_fits(monkeypatch):
    monkeypatch.setattr(qualify.cuda, "physical_gpu_uuid", lambda slot: "GPU-d7f510b8-0381-d595-9a74-3e331f9c4b32")
    with pytest.raises(RuntimeError, match="authorized second A100"):
        qualify.qualify(SimpleNamespace(gpu=0))
