from datetime import datetime, timedelta, timezone

from studies.active_learning.numerical_al_v3_long_horizon_20261129.repartition_pipeline import pending_cut, ready
from studies.active_learning.numerical_al_v3_long_horizon_20261129.run_v3 import METHODS, SEEDS

from src.qgeognn_al.training.predictor import atomic_json


def test_remote_readiness_requires_current_heartbeat():
    checked = datetime(2026, 12, 1, tzinfo=timezone.utc)
    watcher = {"state": "WAITING_FOR_PLAN", "target": 1485, "utc": checked.isoformat()}
    assert ready(watcher, checked)
    assert not ready(watcher, checked + timedelta(seconds=46))
    assert not ready({**watcher, "target": 1005}, checked)


def test_drain_identifies_only_the_last_fit_of_a_complete_budget_round(tmp_path):
    work = tmp_path / "old_plan"
    status = work / "original/status.json"
    status.parent.mkdir(parents=True)
    last = f"{METHODS[-1]}-{SEEDS[2]}"
    atomic_json(status, {"status": "RUNNING", "active": {"trajectory": last, "source_round": 30}})

    assert pending_cut(tmp_path, work) is None

    for method in METHODS:
        for seed in SEEDS[:3]:
            route = f"{method}-{seed}"
            path = tmp_path / "rounds" / route / "round_31" / "fit_receipt.json"
            path.parent.mkdir(parents=True)
            if route != last:
                path.touch()

    assert pending_cut(tmp_path, work) == 1325

    (tmp_path / "rounds" / last / "round_31/fit_receipt.json").touch()
    assert pending_cut(tmp_path, work) is None
