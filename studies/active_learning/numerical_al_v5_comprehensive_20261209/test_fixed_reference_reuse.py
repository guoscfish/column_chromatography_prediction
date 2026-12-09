import copy
from types import SimpleNamespace

import numpy as np
import pytest

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from studies.active_learning.numerical_al_v3_long_horizon_20261129.phase_integrity import checked_array
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr

from studies.active_learning.numerical_al_v5_comprehensive_20261209.run_fixed_reference_reuse import (
    BANK, ControlPoint, SEEDS, SOURCE_METHOD, budget_round, check_splice, persist_control, read, replay_ordered_batch,
)
from studies.active_learning.numerical_al_v5_comprehensive_20261209.verify_fixed_reference_control import require_reuse_proof


def matching_proof():
    return {"target_physical_uuid": "GPU-X", "test_truth_access_count": 0,
            "scientific_archive_lineage": {"status": "PASS", "target": 1485},
            "passes_observed_exact_cross_device_parity": True,
            "paired_C1_rounds": [{"seed": seed, "budget": budget, "target_physical_uuid": "GPU-X",
                                  "new_current_u_refit_verified": budget > 1229, "passes_exact_parity": True,
                                  "ordered_l_and_u_equal": True, "ordered_validation_equal": True,
                                  "checkpoint_tensor_state_equal": True, "fixed_q50_equal": True,
                                  **({"ordered_B32_equal": True} if budget < 1325 else {})}
                                 for seed in SEEDS for budget in range(1229, 1326, 32)]}


@pytest.mark.parametrize("field,value", [
    ("target_physical_uuid", "GPU-Y"), ("new_current_u_refit_verified", False),
    ("checkpoint_tensor_state_equal", False), ("fixed_q50_equal", False),
    ("ordered_l_and_u_equal", False), ("ordered_B32_equal", False),
])
def test_gate_rejects_mismatched_replay_even_with_top_level_pass(field, value):
    proof = matching_proof()
    require_reuse_proof(proof)
    proof["paired_C1_rounds"][1][field] = value
    with pytest.raises(RuntimeError, match="requires exact C1"):
        require_reuse_proof(proof)


def test_gate_rejects_missing_seed_or_missing_archive():
    proof = matching_proof()
    proof["paired_C1_rounds"] = proof["paired_C1_rounds"][:-4]
    with pytest.raises(RuntimeError, match="requires exact C1"):
        require_reuse_proof(proof)
    proof = matching_proof()
    proof["scientific_archive_lineage"]["target"] = 1005
    with pytest.raises(RuntimeError, match="requires exact C1"):
        require_reuse_proof(proof)


def test_archive_replay_requires_intact_bank_and_exact_order(tmp_path):
    context = SimpleNamespace(seed=157, ids=lambda indices: [str(index) for index in indices])
    labeled, pool = np.arange(3), np.arange(3, 39)
    bank = np.random.default_rng(157).normal(size=(39, 2, 512))
    path = tmp_path / BANK
    path.parent.mkdir()
    np.save(path, bank, allow_pickle=False)
    fit = {"checkpoint_sha256": "model", "checkpoint_state_hash": "tensor"}
    choices = select_gradient_ivr(bank, labeled, pool)["selected_candidate_positions"]
    wanted = context.ids(pool[choices])
    digest = sha256_file(path)
    contract = {"method": SOURCE_METHOD, "outer_seed": context.seed, "source_round": budget_round(len(labeled)),
                "source_checkpoint_sha256": "model", "source_checkpoint_state_hash": "tensor",
                "ordered_labeled_ids_hash": stable_hash(context.ids(labeled)),
                "ordered_pool_ids_hash": stable_hash(context.ids(pool)), "selected_ids_ordered_hash": stable_hash(wanted),
                "files": {BANK: digest}, "audit": {"gradient_backend": {"engine": "row"}}}
    assert replay_ordered_batch(tmp_path, contract, labeled, pool, wanted, context, fit) == digest
    wrong = wanted[::-1]
    contract["selected_ids_ordered_hash"] = stable_hash(wrong)
    with pytest.raises(RuntimeError, match="ordered B32"):
        replay_ordered_batch(tmp_path, contract, labeled, pool, wrong, context, fit)
    bank[0, 0, 0] += 1
    np.save(path, bank, allow_pickle=False)
    with pytest.raises(RuntimeError, match="wrong source, order or engine"):
        replay_ordered_batch(tmp_path, contract, labeled, pool, wrong, context, fit)


def test_stage_a_splice_must_bind_the_identical_fit_and_context(tmp_path):
    context = SimpleNamespace(context_contract={"frozen": True}, preprocessing={"target_scales": {"V1": 2, "V2": 4}},
                              training_config=lambda member: {"member": member})
    admitted = {"source_receipt_sha256": "stage-A", "fit": {"checkpoint_sha256": "model", "checkpoint_state_hash": "tensor"},
                "validation": {"combined_normalized_rmse": 0.4}}
    source = {"source_receipt_sha256": "stage-A", **admitted["fit"], "context_hash": stable_hash(context.context_contract),
              "target_scales": context.preprocessing["target_scales"], "training": {"member": 0}}
    record = {"source_fit_receipt_sha256": "stage-A", "fit": dict(admitted["fit"]), "validation": admitted["validation"]}
    check_splice(context, source, record, tmp_path, admitted)
    changed = copy.deepcopy(record)
    changed["fit"]["checkpoint_sha256"] = "different"
    with pytest.raises(RuntimeError, match="L429 splice differs"):
        check_splice(context, source, changed, tmp_path, admitted)


def test_control_point_supports_existing_analysis_and_detects_resume_drift(tmp_path):
    truth = np.array([[2., 4.], [3., 5.]])
    indices = np.array([7, 9])
    predictions = np.array([[1., 2., 3., 4., 5., 6.], [2., 3., 4., 5., 6., 7.]])
    scales = {"V1": 1., "V2": 2.}
    context = SimpleNamespace(seed=157, validation_truth=truth, roles={"validation": indices},
                              preprocessing={"target_scales": scales})
    point = ControlPoint(predictions, point_metrics(truth, predictions, scales), {"origin": "V2_Stage_A"})
    row = persist_control(tmp_path, point, 1, context, None)
    assert row["fit_sha256"] == sha256_file(tmp_path / "fit_receipt.json") and not row["new_full_fit"]
    receipt = read(tmp_path / "fit_receipt.json")
    assert np.array_equal(checked_array(tmp_path, receipt, "validation_indices"), indices)
    assert np.array_equal(checked_array(tmp_path, receipt, "validation_predictions"), predictions)
    assert persist_control(tmp_path, point, 1, context, None) == row
    np.save(tmp_path / "validation_indices.npy", indices[::-1], allow_pickle=False)
    with pytest.raises(RuntimeError, match="payload differs"):
        persist_control(tmp_path, point, 1, context, None)
