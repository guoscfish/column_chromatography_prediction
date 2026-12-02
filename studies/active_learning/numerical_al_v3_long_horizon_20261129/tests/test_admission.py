from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.qgeognn_al.active_learning_v2.lcmd import lcmd_tp_select
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json
from studies.active_learning.numerical_al_v2_20261127.numerical_selectors import lcmd_tp_v2
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import admission


def sample_ids(indices):
    return [f"row-{index}" for index in indices]


@pytest.mark.parametrize("seed", admission.SEEDS)
def test_formal_split_matches_source_map(seed):
    partition = admission.formal_partition(seed)
    assert partition.role.value_counts().to_dict() == {"u0": 2997, "test": 417, "validation": 416, "l0": 333}
    assert partition.sample_id.is_unique


def test_replay_appends_selected_order_and_keeps_pool_order():
    context = SimpleNamespace(ids=sample_ids)
    labeled = np.arange(3)
    pool = np.arange(3, 41)
    positions = np.arange(7, 39)[::-1]
    batch = sample_ids(positions)
    next_l, next_u = admission._advance(context, labeled, pool, batch)
    assert np.array_equal(next_l, np.r_[labeled, positions])
    assert next_u.tolist() == [3, 4, 5, 6, 39, 40]
    with pytest.raises(RuntimeError, match="unique B32"):
        admission._advance(context, labeled, pool, [*batch[1:], batch[1]])
    with pytest.raises(RuntimeError, match="current U"):
        admission._advance(context, labeled, pool, [*batch[1:], "row-0"])


@pytest.mark.parametrize("method", ["gradient_ivr32", "cw_lcmd"])
def test_selection_receipt_binds_order_not_only_id_set(tmp_path, method):
    context = SimpleNamespace(ids=sample_ids, seed=157)
    labeled = np.array([3, 2, 1, 0])
    pool = np.arange(4, 70)
    positions = np.arange(32)[::-1]
    selected = sample_ids(pool[positions])
    fit = {"checkpoint_sha256": "checkpoint", "checkpoint_state_hash": "tensor-state"}
    shared = {"method": method, "outer_seed": 157, "source_round": 3}
    if method == "cw_lcmd":
        contract = {"input": {**shared, "ordered_current_ids_hash": stable_hash(sample_ids(np.r_[labeled, pool])),
                              "L_t_ids_hash": ids_hash(sample_ids(labeled)), "U_t_ids_hash": ids_hash(sample_ids(pool)),
                              "evaluation_checkpoint_sha256": "checkpoint",
                              "evaluation_checkpoint_state_hash": "tensor-state", "test_truth_access_count": 0}}
        position_col = "previous_U_t_position"
    else:
        contract = {**shared, "ordered_labeled_ids_hash": stable_hash(sample_ids(labeled)),
                    "ordered_pool_ids_hash": stable_hash(sample_ids(pool)),
                    "source_checkpoint_sha256": "checkpoint", "source_checkpoint_state_hash": "tensor-state"}
        position_col = "pool_position"
    contract["selected_ids_ordered_hash"] = stable_hash(selected)
    artifact = tmp_path / "acquisition_artifacts"
    artifact.mkdir()
    contract_path = artifact / "contract.json"
    table_path = artifact / "selected_next_batch.csv"
    atomic_json(contract_path, contract)
    pd.DataFrame({"sample_id": selected, "canonical_index": pool[positions],
                  position_col: positions, "selection_order": np.arange(32)}).to_csv(table_path, index=False)
    receipt = {"method": method, "fit": fit, "outgoing_ids": selected, "acquisition_contract_hash": stable_hash(contract),
               "files": {str(path.relative_to(tmp_path)): sha256_file(path) for path in (contract_path, table_path)}}
    admission._verify_selection(tmp_path, receipt, context, labeled, pool, 3)
    with pytest.raises(RuntimeError, match="ordered L/U"):
        admission._verify_selection(tmp_path, receipt, context, labeled[::-1], pool, 3)
    with table_path.open("a") as stream:
        stream.write("\n")
    with pytest.raises(RuntimeError, match="artifact bytes differ"):
        admission._verify_selection(tmp_path, receipt, context, labeled, pool, 3)


def test_legacy_cw_empty_cluster_fails_closed():
    pool, existing = np.ones((3, 1)), np.array([[0.0], [1.0]])
    with pytest.raises(RuntimeError, match="empty largest cluster"):
        lcmd_tp_select(pool, existing, 2)
    assert lcmd_tp_v2(pool, existing, 2).selected_pool_positions.tolist() == [0, 1]


def test_archive_only_does_not_authorize_a_continuation():
    with pytest.raises(RuntimeError, match="live Stage A root is required"):
        admission.admit_trajectory(None, None, None, "random", None, None)
