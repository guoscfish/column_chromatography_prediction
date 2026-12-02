"""Check the dedicated standby watcher without launching CUDA jobs."""

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import repartition_control
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import repartition_l1485_worker as worker


def test_watcher_stands_by_and_retries_busy_shard(tmp_path, monkeypatch):
    root = tmp_path / "run"
    control = tmp_path / "control"
    control.mkdir()
    args = SimpleNamespace(
        output=root, watch_control=control, plan=control / "plan_1485.json",
        parent_plan=tmp_path / "parent.json", parity=tmp_path / "parity.json",
        third_parity=tmp_path / "third.json", extension_authorization=tmp_path / "auth.json",
        anchor_root=tmp_path / "anchor", stage_a=tmp_path / "a", lease_root=tmp_path / "lease",
        poll_seconds=1, stop_after_main_fits=None, stop_file=[], shard="third_2357", gpu=0,
    )
    for path in (args.parity, args.third_parity, args.extension_authorization):
        path.touch()
    shard = {"name": args.shard, "gpu_uuid": worker.THIRD_A100, "seeds": [2357]}
    seq._write_json_once(args.plan, {"target": 1485, "shards": [shard]})
    digest = sha256_file(args.plan)
    pin = worker.active_plan(root)
    completion = worker.shard_directory(root, digest, args.shard) / "completed.json"
    states = []
    watch_path = control / f"{args.shard}_watch.json"

    def sleep(_):
        states.append(seq._json(watch_path)["state"])
        if not pin.is_file():
            seq._write_json_once(pin, {"plan_sha256": digest})

    calls = []

    def launch(command, **_):
        calls.append(command)
        assert "--watch-control" not in command
        assert command[command.index("--parent-plan") + 1] == str(args.parent_plan)
        assert command[command.index("--third-parity") + 1] == str(args.third_parity)
        assert str(control / "STOP") in command and str(control / "STOP_REQUESTED") in command
        if len(calls) == 1:
            return SimpleNamespace(returncode=worker.BUSY)
        seq._write_json_once(completion, {
            "target": 1485, "plan_sha256": digest, "shard": args.shard,
            "gpu_uuid": shard["gpu_uuid"], "seeds": shard["seeds"], "trajectories": 6,
            "test_truth_access_count": 0,
        })
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(worker.cuda, "physical_gpu_uuid", lambda _: worker.THIRD_A100)
    monkeypatch.setattr(worker.time, "sleep", sleep)
    monkeypatch.setattr(worker.subprocess, "run", launch)
    assert worker.watch(args) == 0
    assert worker.watch(args) == 0
    assert states == ["WAITING_FOR_PLAN", "WAITING_FOR_GPU"]
    assert len(calls) == 2
    assert seq._json(watch_path)["state"] == "COMPLETE"


def test_old_original_shard_excludes_reassigned_worker(tmp_path, monkeypatch):
    root = tmp_path / "run"
    args = SimpleNamespace(
        output=root, plan=tmp_path / "new-plan.json", parent_plan=tmp_path / "parent.json",
        parity=tmp_path / "parity.json", third_parity=tmp_path / "third.json",
        extension_authorization=tmp_path / "auth.json", anchor_root=tmp_path / "anchor",
        stage_a=tmp_path / "a", lease_root=tmp_path / "lease", shard="third_2357", gpu=0,
    )
    prior = root / "parallel/parent-digest/original"
    seq._write_json_once(root / "queue_contract.json", {})
    seq._write_json_once(args.parent_plan, {"parity_receipt_sha256": "parent-parity"})
    seq._write_json_once(prior / "worker_contract.json", {
        "worker_source_sha256": sha256_file(Path(worker.parent_worker.__file__)),
    })
    plan = {"parent_plan_sha256": "parent-digest", "source_queue_sha256": "queue-digest",
            "shards": [{"name": args.shard, "gpu_uuid": worker.THIRD_A100, "seeds": [2357]}]}
    monkeypatch.setattr(repartition_control, "verify_published_plan", lambda *_: (plan, "child-digest"))
    monkeypatch.setattr(worker.parent_worker, "check_inputs", lambda: None)
    for name in ("verify_release", "verify_parity", "verify_boundary"):
        monkeypatch.setattr(worker.parent_worker, name, lambda *unused: None)
    monkeypatch.setattr(worker.cuda, "physical_gpu_uuid", lambda _: worker.THIRD_A100)
    monkeypatch.setattr(worker.cuda, "bind_cuda_before_runtime", lambda _: None)
    monkeypatch.setattr(worker.cuda, "legacy_adapter", lambda: None)
    with ExitStack() as guard:
        worker.exclusive(guard, prior / ".worker.lock")
        assert worker.run(args) == worker.BUSY
