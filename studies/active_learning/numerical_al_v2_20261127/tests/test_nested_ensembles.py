"""Numerical and artifact-boundary checks for nested committee diagnostics."""
from collections import defaultdict

import numpy as np
import pytest

from studies.active_learning.numerical_al_v2_20261127.compare_nested_ensembles import (
    PROTOCOL, committee_splits, perturbation, plot_diagnostics, read_json, score_state, shape_diagnostics,
)
from studies.active_learning.numerical_al_v2_20261127.posterior import ensemble_factors


def test_disjoint_splits_and_degenerate_bootstrap():
    rng = np.random.default_rng(4)
    leave_one_out = committee_splits(3, 24, rng)
    assert len(leave_one_out) == 3
    assert all(mode == "leave_one_out_vs_full" and len(left) == 2 and len(right) == 3
               for mode, left, right in leave_one_out)
    for k, expected in ((5, 10), (10, 24)):
        halves = committee_splits(k, 24, rng)
        assert len(halves) == expected
        assert len({left for _, left, _ in halves}) == expected
        for mode, left, right in halves:
            assert mode == "disjoint_balanced_halves"
            assert set(left).isdisjoint(right)
            assert sorted((*left, *right)) == list(range(k))
            assert abs(len(left) - len(right)) <= 1
    protocol = {**read_json(PROTOCOL), "bootstrap_repetitions": 8}
    perturb = perturbation(157, np.ones((3, 8, 2)), np.zeros(8), 4, protocol)
    assert len(perturb[0]) == 8
    assert perturb[2][0]["defined_replicates"] == 0
    assert np.all(np.isnan(perturb[-1]))


def test_realized_rank_is_limited_by_centered_prefix_length():
    rng = np.random.default_rng(11)
    q50 = rng.normal(size=(10, 63, 2))
    for k in (3, 5, 10):
        summary, spectrum = shape_diagnostics(157, k, ensemble_factors(q50[:k]))
        assert summary["max_rank"] == summary["numerical_rank"] == len(spectrum) == k - 1
        assert summary["effective_rank"] <= k - 1 + 1e-12
        assert summary["full_covariance_singular"]


def test_full_pool_scoring_publishes_legal_unique_batches_and_cost(tmp_path):
    protocol = {**read_json(PROTOCOL), "bootstrap_repetitions": 8, "max_balanced_partitions": 4}
    rng = np.random.default_rng(29)
    n_pool, n_dev = 260, 80
    q50 = rng.normal(size=(10, n_pool + n_dev, 2))
    state = {
        "pool": np.arange(n_pool),
        "pool_ids": np.asarray([f"mock_{row}" for row in range(n_pool)]),
        "q50": q50,
        "truth": q50[0, n_pool:] + rng.normal(size=(n_dev, 2)),
        "groups": np.repeat(np.arange(n_dev // 2), 2),
        "receipt": {
            "arrays_sha256": "mock",
            "members": [
                {"member": i, "reused": i == 0, "inference_seconds": 0.25, "charged_training_seconds": 2 * i}
                for i in range(10)
            ],
        },
    }
    records = defaultdict(list)
    score_state(157, state, protocol, records)
    assert len(records["selected_rows"]) == 3 * 3 * 32
    assert len(records["pool_scores"]) == 3 * n_pool
    assert len(records["prefix_comparisons"]) == 9
    assert len(records["development_endpoints"]) == 12
    for k in (3, 5, 10):
        risks = [row for row in records["risk_and_cost"] if row["k"] == k]
        assert len(risks) == 3
        for risk in risks:
            rows = [row for row in records["selected_rows"] if row["k"] == k and row["method"] == risk["method"]]
            assert {row["selection_rank"] for row in rows} == set(range(1, 33))
            assert len({row["sample_id"] for row in rows}) == 32
            assert risk["charged_prefix_member_fits"] == k - 1
            assert risk["charged_prefix_training_seconds"] == k * (k - 1)
            assert risk["measured_prefix_inference_seconds"] == pytest.approx(k / 4)
            assert 0 < risk["conditional_residual_risk"] <= risk["initial_risk"]
        best = risks[1]
        assert best["method"] == "ivr_forward_greedy"
    output = tmp_path / "synthetic_committee_diagnostics.png"
    plot_diagnostics(output, records)
    assert output.read_bytes().startswith(b"\x89PNG")


def test_import_binds_members_to_frozen_split_and_rejects_prediction_reordering(tmp_path):
    import io
    import json
    import tarfile

    import pandas as pd

    from src.qgeognn_al.active_learning_v2.benchmark_protocol import initialization_seed, seed_config
    from src.qgeognn_al.active_learning_v2.cache import array_hash
    from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
    from src.qgeognn_al.artifacts import sha256_file
    from studies.active_learning.numerical_al_v2_20261127.compare_nested_ensembles import (
        CONFIG, MEMBER_PLAN, PREDICTION_COLUMNS, SPLITS, STUDY, archive_record, load_state,
    )

    seed = 157
    frozen = archive_record(seed, "random", "round_00/contract.json")
    source = frozen["input"]
    suite = STUDY.parents[2] / "reports/eit_cuda_three_methods_20261124/archives"
    split_path = SPLITS / f"row_seed_{seed}.csv"
    rows = pd.read_csv(split_path, dtype={"sample_id": str}).set_index("canonical_index")
    with tarfile.open(suite / f"random-{seed}.tar.gz", "r:gz") as archive:
        prefix = f"raw_results/trajectories/random-{seed}/rounds/random/round_00"
        labeled = np.load(io.BytesIO(archive.extractfile(f"{prefix}/labeled_indices.npy").read()))
        pool = np.load(io.BytesIO(archive.extractfile(f"{prefix}/unlabeled_indices.npy").read()))
    validation = rows.index[rows.role.eq("validation")].to_numpy()
    state = {"labeled": labeled, "pool": pool, "validation": validation}
    for name, positions in list(state.items()):
        state[f"{name}_ids"] = rows.loc[positions, "sample_id"].to_numpy(dtype=str)
    state["predictions"] = np.random.default_rng(seed).normal(size=(10, len(pool) + len(validation), 6)).astype(np.float32)
    state["validation_truth"] = np.zeros((len(validation), 2))
    path = tmp_path / f"seed_{seed}_round_00"
    path.mkdir()
    np.savez_compressed(path / "arrays.npz", **state)
    stable_receipt = {
        "seed": seed, "source_round": 0, "labels": len(labeled), "pool_rows": len(pool),
        "validation_rows": len(validation), "test_truth_access_count": 0,
        "source_receipt_hash": stable_hash(frozen), "sequential_code_hash": source["code_hash"],
        "source_checkpoint_sha256": frozen["checkpoint_sha256"],
        "source_checkpoint_state_hash": frozen["checkpoint_state_hash"],
        "source_data_sha256": CONFIG["source_sha256"], "graph_cache_sha256": CONFIG["graph_cache_sha256"],
        "frozen_config_sha256": sha256_file(STUDY / "FROZEN_CONFIG.json"),
        "plan_sha256": sha256_file(MEMBER_PLAN),
        "a100_stage_a_queue_contract_sha256": read_json(MEMBER_PLAN)["stage_a_queue_contract_sha256"],
        "gpu_name": read_json(MEMBER_PLAN)["gpu_model"],
        "gpu_uuid": read_json(MEMBER_PLAN)["gpu_uuid"],
        "deterministic_algorithms": True, "evaluate_prefixes": [3, 5, 10], "ensemble_size": 10,
        "new_main_fits": 0, "new_auxiliary_fits": 9, "reused_stage_b_auxiliary_fits": 0,
        "split_file_sha256": sha256_file(split_path),
        "arrays_sha256": sha256_file(path / "arrays.npz"),
        "validation_ids_hash": ids_hash(state["validation_ids"].tolist()),
        "ordered_validation_ids_hash": stable_hash(state["validation_ids"].tolist()),
        "label_access_audit": [{"roles": "l0"}, {"roles": "validation"}],
        "prediction_columns": PREDICTION_COLUMNS, "prediction_units": "mL",
        "prediction_role": "current_U_t_then_validation",
        **{key: source[key] for key in ("L_t_ids_hash", "U_t_ids_hash", "ordered_L_t_hash",
                                      "ordered_U_t_hash", "endpoint_scales")},
    }
    members = []
    for i, predictions in enumerate(state["predictions"]):
        digest = f"{i:064x}"
        members.append({
            "member": i, "seed": seed, "source_round": 0, "reused": i == 0,
            "origin": "diagnostic_a100_fit" if i else "historical_random_cuda_anchor",
            "training_seed": seed_config(seed, i)["seed"], "initialization_seed": initialization_seed(seed, i),
            "initialization_hash": digest if i else frozen["initialization_hash"],
            "checkpoint_sha256": digest if i else frozen["checkpoint_sha256"],
            "checkpoint_state_hash": digest if i else frozen["checkpoint_state_hash"],
            "fit_audit_sha256": digest if i else frozen["files"]["model/fit_audit.json"],
            "fit_contract_hash": digest if i else frozen["evaluation_fit_contract_hash"],
            "train_ids_hash": source["L_t_ids_hash"], "validation_ids_hash": stable_receipt["validation_ids_hash"],
            "prediction_role": stable_receipt["prediction_role"],
            "ordered_prediction_ids_hash": stable_hash(np.r_[state["pool_ids"], state["validation_ids"]].tolist()),
            "prediction_sha256": array_hash(predictions), "training_seconds": 10.0, "inference_seconds": 0.5,
            "charged_training_seconds": 10.0 if i else 0.0, "test_truth_access_count": 0,
        })
    receipt = {
        **stable_receipt, "members": members, "charged_training_seconds": 90.0,
        "member_checkpoint_sha256": [member["checkpoint_sha256"] for member in members],
    }
    (path / "receipt.json").write_text(json.dumps(receipt))
    loaded = load_state(tmp_path, seed, read_json(PROTOCOL))
    assert loaded["q50"].shape == (10, len(pool) + len(validation), 2)
    # The total array is repacked and signed, but an individual member prediction
    # still must match its own numerical digest.
    state["predictions"][1] = state["predictions"][1, ::-1]
    np.savez_compressed(path / "arrays.npz", **state)
    receipt["arrays_sha256"] = sha256_file(path / "arrays.npz")
    (path / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="committee provenance"):
        load_state(tmp_path, seed, read_json(PROTOCOL))
