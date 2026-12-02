"""CPU-only tests for the continuation receipts and execution policy."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file

from studies.active_learning.numerical_al_v3_long_horizon_20261129 import run_v3


class Store:
    def __init__(self):
        self.directory = None
        self.audit = []

    def freeze_acquisitions(self, ids):
        assert len(ids) == len(set(ids))
        self.frozen = set(ids)

    def reveal(self, ids, purpose):
        assert purpose == "after_acquisition_fit"
        assert self.directory.joinpath("selection_receipt.json").is_file()
        assert set(ids) <= self.frozen
        self.audit.append({"roles": "u0", "requested_rows": len(ids), "requested_ids_hash": ids_hash(ids)})
        return np.zeros((len(ids), 2), dtype=np.float32)


def fixture_trajectory(tmp_path):
    store = Store()
    context = SimpleNamespace(
        seed=157, l0_truth=np.zeros((333, 2), dtype=np.float32),
        roles={"validation": np.arange(417, 433)}, preprocessing={"target_scales": {"V1": 1.0, "V2": 1.0}},
        ids=lambda indices: [f"sample-{row}" for row in indices],
        training_config=lambda _member: {"max_epochs": 200},
        context_contract={},
        new_method_store=lambda: store,
    )
    labeled, pool = np.arange(333), np.arange(333, 417)
    checkpoint = tmp_path / "common.pt"
    checkpoint.write_bytes(b"original")
    digest = sha256_file(checkpoint)
    base = {
        "labeled": labeled, "pool": pool, "checkpoint": checkpoint, "previous_rounds": [],
        "source_receipt_sha256": "common-seal",
        "fit": {"checkpoint_sha256": digest, "checkpoint_state_hash": "state", "initialization_hash": "init",
                "initialization_seed": 42, "input": {
                    "L_t_ids_hash": ids_hash(context.ids(labeled)),
                    "training_config": context.training_config(0),
                }},
    }
    state = run_v3.Trajectory("fixed_chemical32", context, tmp_path / "fixed", tmp_path, base)
    state.checkpoint().parent.mkdir(parents=True)
    state.checkpoint().write_bytes(checkpoint.read_bytes())
    store.directory = state.directory
    return state


def test_worklist_fit_caps_and_priority():
    first = list(run_v3.phase_tasks(15))
    second = list(run_v3.phase_tasks(21))
    assert len(first) == 375 and len(second) == 555
    assert run_v3.expected_fits(15) == {"main_fits": 375, "auxiliary_fits": 120}
    assert run_v3.expected_fits(21) == {"main_fits": 555, "auxiliary_fits": 180}
    assert first == second[:len(first)]
    assert first[:5] == [(0, "fixed_chemical32", seed) for seed in run_v3.SEEDS]
    assert [method for index, method, seed in first if index == 3 and seed == 157] == list(run_v3.METHODS)
    assert max(round_index for round_index, _, _ in second) == 20


def test_historical_common_fit_schema_and_tamper(tmp_path):
    state = fixture_trajectory(tmp_path)
    state.verify_fit_binding(state.base_fit)
    state.checkpoint().write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="checkpoint"):
        state.verify_fit_binding(state.base_fit)


def test_seal_before_reveal_and_exact_ordered_transition(tmp_path):
    state = fixture_trajectory(tmp_path)
    ids = state.context.ids(state.pool[31::-1])
    selection = {**state.round_identity(), "outgoing_ids": ids, "auxiliary_fits": [], "elapsed_seconds": 0.12}
    with pytest.raises(FileNotFoundError):
        state.reveal_next(selection)
    directory = state.directory
    seq._write_json_once(directory / "selection_receipt.json", selection)
    state.reveal_next(selection)
    assert state.context.ids(state.labeled[-32:]) == ids
    assert np.array_equal(state.pool, np.arange(365, 417))
    assert state.round == 1
    access = seq._json(directory / "reveal_receipt.json")
    assert access["selected_ids_ordered_hash"] == stable_hash(ids)
    assert access["test_truth_access_count"] == 0


def test_b32_rejects_duplicates_and_non_pool():
    pool = [str(row) for row in range(100)]
    legal = pool[31::-1]
    assert np.array_equal(run_v3.b32_positions(legal, pool), np.arange(31, -1, -1))
    with pytest.raises(RuntimeError, match="unique B32"):
        run_v3.b32_positions(legal[:-1] + [legal[0]], pool)
    with pytest.raises(RuntimeError, match="outside"):
        run_v3.b32_positions(legal[:-1] + ["hidden"], pool)


def test_phase_two_blocks_incomplete_or_mutated_l813(tmp_path):
    with pytest.raises(RuntimeError, match="complete L813"):
        run_v3.phase_one_gate(tmp_path, None)
    terminals = {}
    for method in run_v3.METHODS:
        for seed in run_v3.SEEDS:
            key = f"{method}-{seed}"
            path = tmp_path / "rounds" / key / "round_15" / "fit_receipt.json"
            seq._write_json_once(path, {"method": method, "seed": seed})
            terminals[key] = sha256_file(path)
    completion = tmp_path / "phase_1_completed.json"
    seq._write_json_once(completion, {
        **run_v3.expected_fits(15), "target": 813, "trajectories": 30,
        "test_truth_access_count": 0, "terminal_fit_receipts_sha256": terminals,
    })
    review = tmp_path / "review.json"
    seq._write_json_once(review, {
        "decision": "CONTINUE_TO_L1005",
        "phase_1_completed_sha256": sha256_file(completion),
        "frozen_config_sha256": sha256_file(run_v3.CONFIG),
        "test_truth_access_count": 0,
    })
    assert run_v3.phase_one_gate(tmp_path, review) == sha256_file(review)
    path.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="differs"):
        run_v3.phase_one_gate(tmp_path, review)


def test_archive_interruption_preserves_complete_cache(tmp_path):
    artifacts = tmp_path / "acquisition_artifacts"
    complete = artifacts / "ensemble_member_1"
    incomplete = artifacts / "ensemble_member_2"
    complete.mkdir(parents=True)
    incomplete.mkdir()
    (complete / "best.pt").write_bytes(b"complete")
    (incomplete / "best.pt").write_bytes(b"partial")
    archive_root = tmp_path / "attempts"
    run_v3.seal_attempt(artifacts, archive_root, "interrupt", [complete.relative_to(artifacts)])
    archived, = archive_root.iterdir()
    assert (archived / incomplete.relative_to(artifacts) / "best.pt").read_bytes() == b"partial"
    assert (complete / "best.pt").read_bytes() == b"complete"
    assert not incomplete.exists()
