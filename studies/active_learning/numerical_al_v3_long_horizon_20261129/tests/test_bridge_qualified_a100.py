"""Check the exact, read-only bridge plan and cross-device cache boundary."""

import pytest

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import bridge_qualified_a100 as bridge


SECOND = "GPU-87cabcde-0000-0000-0000-000000000000"


def fixture_original_cut(root):
    missing = sorted(route for route in bridge.ROUTES if not route.startswith("hybrid-"))[:16]
    for route in bridge.ROUTES:
        method = route.rsplit("-", 1)[0]
        end = bridge.OLD_ROUND if route in missing else bridge.TARGET_ROUND
        for number in range(bridge.starting_round(method), end + 1):
            path = bridge.fit_path(root, route, number)
            seq._write_json_once(path, {"route": route, "round": number})
            if number < end:
                seq._write_json_once(path.with_name("selection_receipt.json"), {
                    "auxiliary_fits": [{"reused": False}, {"reused": False}] if method == "hybrid" else [],
                })
    return missing


def test_bridge_pins_all_heads_and_refuses_changed_selection(tmp_path):
    root = tmp_path / "run"
    missing = fixture_original_cut(root)
    path = bridge.fit_path(root, missing[0], bridge.OLD_ROUND).with_name("selection_receipt.json")
    seq._write_json_once(path, {"original_outgoing": "kept"})
    plan = bridge.capture_plan(root, "queue", "parity", SECOND)
    assert plan["missing_routes"] == missing
    assert len(plan["starting_heads"]) == 30
    assert plan["initial_counts"] == {"main_fits": 299, "auxiliary_fits": 100}
    bridge.verify_plan(root, plan, "queue", "parity", SECOND)
    path.write_text("{}")
    with pytest.raises(RuntimeError, match="selection evidence"):
        bridge.verify_plan(root, plan, "queue", "parity", SECOND)


def test_old_complete_unsealed_model_is_archived_once_and_not_reused(tmp_path):
    root, control = tmp_path / "run", tmp_path / "control"
    method = "random-157"
    seq._write_json_once(bridge.fit_path(root, method, bridge.OLD_ROUND), {"round": 12})
    destination = bridge.fit_path(root, method, bridge.TARGET_ROUND)
    model = destination.parent / "model"
    model.mkdir(parents=True)
    checkpoint = model / "best.pt"
    checkpoint.write_bytes(b"original unsealed A100 checkpoint")
    original = sha256_file(checkpoint)
    declaration = {"plan_sha256": "plan", "gpu_uuid": SECOND}
    intent_path = bridge.prepare_operation(root, control, method, declaration)
    archived = (destination.parent.parent / "attempts" / destination.parent.name
                / "before_second_a100_bridge" / "best.pt")
    assert sha256_file(archived) == original and not model.exists()
    model.mkdir()
    checkpoint.write_bytes(b"new unsealed A100 checkpoint")
    assert bridge.prepare_operation(root, control, method, declaration) == intent_path
    assert checkpoint.read_bytes() == b"new unsealed A100 checkpoint"
    assert sha256_file(archived) == original


def test_bridge_scope_blocks_already_sealed_unattributed_fit(tmp_path):
    root, control = tmp_path / "run", tmp_path / "control"
    method = "random-157"
    seq._write_json_once(bridge.fit_path(root, method, bridge.OLD_ROUND), {"round": 12})
    seq._write_json_once(bridge.fit_path(root, method, bridge.TARGET_ROUND), {"round": 13})
    with pytest.raises(RuntimeError, match="non-attributed"):
        bridge.prepare_operation(root, control, method, {"gpu_uuid": SECOND})
