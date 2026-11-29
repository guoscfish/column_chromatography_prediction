import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.qgeognn_al.active_learning_v2.cache import array_hash
from src.qgeognn_al.artifacts import sha256_file

from studies.active_learning.numerical_al_v2_20261127 import run_a100_ensemble_diagnostics as diagnostics


def test_preselected_member_roster_and_a100_evidence():
    plan = diagnostics.check_plan()
    assert [(state["round"], state["members"], state["mode"]) for state in plan["states"]] == [
        (0, 10, "fit"), (6, 3, "fit"), (15, 3, "reuse-stage-b"), (21, 3, "fit"),
    ]
    stage_a = diagnostics.STUDY / "receipts/a100_stage_a/full/queue_contract.json"
    packages, digest = diagnostics.verify_stage_a(stage_a, plan)
    assert packages["torch"] == "2.10.0+cu128"
    assert digest == plan["stage_a_queue_contract_sha256"]


def test_partial_fit_does_not_get_charged_twice(tmp_path):
    runtime = tmp_path / "fit"
    runtime.mkdir()
    (runtime / "training_progress.json").write_text('{"epoch": 1}\n')
    context = SimpleNamespace()
    with pytest.raises(RuntimeError, match="partial member fit requires reconciliation"):
        diagnostics.train_member(context, [], [], [], 1, 0, tmp_path)


def test_reused_member_requires_exact_protected_fit_and_predictions(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    audit = tmp_path / "fit_audit.json"
    fit = {
        "checkpoint_state_hash": "state", "fit_contract_hash": "contract", "initialization_seed": 1,
        "initialization_hash": "init", "train_ids_hash": "l", "validation_ids_hash": "v", "training_seconds": 1.0,
    }
    audit.write_text(json.dumps(fit))
    identity = {"origin": diagnostics.ANCHOR_ORIGIN, "member": 0}
    values = np.arange(18, dtype=np.float32).reshape(3, 6)
    output = tmp_path / "member"
    output.mkdir()
    file = output / "predictions.npy"
    np.save(file, values, allow_pickle=False)
    receipt = {
        **identity, **fit, "test_truth_access_count": 0, "files": {"predictions.npy": sha256_file(file)},
        "prediction_sha256": array_hash(values), "checkpoint_sha256": sha256_file(checkpoint),
        "fit_audit_sha256": sha256_file(audit),
    }
    (output / "member_receipt.json").write_text(json.dumps(receipt))
    data, recorded = diagnostics.read_saved_member(output, identity, [4, 6, 8], (checkpoint, audit, fit))
    np.testing.assert_array_equal(data, values)
    assert recorded == receipt
    checkpoint.write_bytes(b"changes")
    with pytest.raises(RuntimeError, match="sealed member fit source changed"):
        diagnostics.read_saved_member(output, identity, [4, 6, 8], (checkpoint, audit, fit))
