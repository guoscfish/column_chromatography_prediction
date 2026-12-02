"""Exercise the passive shard watcher without a real GPU or child process."""

from types import SimpleNamespace

import pytest

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import parallel_worker_watch as watcher


ORIGINAL = "GPU-d7f510b8-0381-d595-9a74-3e331f9c4b32"


def args_for(tmp_path):
    control, root = tmp_path / "control", tmp_path / "run"
    control.mkdir()
    root.mkdir()
    return SimpleNamespace(
        control=control, run_root=root, parity=tmp_path / "parity.json",
        shard="original", gpu=0, poll_seconds=1, wait_seconds=0, chunk_size=5,
        limit_peer_lead=False, phase_one_review=None, anchor_root=tmp_path / "anchor",
        stage_a=tmp_path / "stage_a", lease_root=tmp_path / "lease", target=None,
        extension_authorization=None,
    )


def test_waits_for_plan_without_dispatching(tmp_path, monkeypatch):
    args = args_for(tmp_path)
    path = args.control / "plan_813.json"
    config = {"target": 813, "shards": [{"name": "original", "gpu_uuid": ORIGINAL, "seeds": [157, 887, 2357]}]}
    monkeypatch.setattr(watcher.time, "sleep", lambda _: seq._write_json_once(path, config))
    states = []
    assert watcher.wait_plan(args, 813, ORIGINAL, lambda state, **_: states.append(state)) == (
        path, sha256_file(path), config["shards"][0],
    )
    assert states == ["WAITING_FOR_PLAN"]
    (args.control / "STOP").touch()
    with pytest.raises(watcher.PipelineStopped):
        watcher.wait_plan(args, 813, ORIGINAL, lambda *_: None)


def test_busy_worker_retried_until_sealed_and_no_duplicate_start(tmp_path, monkeypatch):
    args = args_for(tmp_path)
    args.parity.touch()
    path = args.control / "plan_813.json"
    plan = {"target": 813}
    seq._write_json_once(path, plan)
    digest = sha256_file(path)
    shard = {"name": "original", "gpu_uuid": ORIGINAL, "seeds": [157, 887, 2357]}
    completion = args.run_root / "parallel" / digest / "original/completed.json"
    calls, states = [], []

    def launch(command, **_):
        calls.append(command)
        if len(calls) == 1:
            return SimpleNamespace(returncode=75)
        seq._write_json_once(completion, {
            "target": 813, "plan_sha256": digest, "shard": "original", "gpu_uuid": ORIGINAL,
            "seeds": shard["seeds"], "trajectories": 18, "test_truth_access_count": 0,
        })
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(watcher.time, "sleep", lambda _: None)
    monkeypatch.setattr(watcher.subprocess, "run", launch)
    watcher.dispatch(args, 813, path, digest, shard, lambda state, **_: states.append(state))
    watcher.dispatch(args, 813, path, digest, shard, lambda state, **_: states.append(state))
    assert len(calls) == 2
    assert states == ["RUNNING_SHARD_CHUNK", "WAITING_FOR_GPU", "RUNNING_SHARD_CHUNK", "SHARD_SEALED", "SHARD_SEALED"]


def test_incorrect_gpu_fails_before_waiting(tmp_path, monkeypatch):
    args = args_for(tmp_path)
    monkeypatch.setattr(watcher.cuda, "physical_gpu_uuid", lambda _: "GPU-unassigned")
    with pytest.raises(RuntimeError, match="assigned physical"):
        watcher.watch(args)
    assert seq._json(args.control / "original_watch.json")["state"] == "FAILED"


def test_extension_waits_for_plan_pin_and_authorization(tmp_path, monkeypatch):
    args = args_for(tmp_path)
    args.parity.touch()
    args.extension_authorization = args.control / "authorization.json"
    path = args.control / "plan_1485.json"
    shard = {"name": "original", "gpu_uuid": ORIGINAL, "seeds": [157, 887, 2357]}
    seq._write_json_once(path, {"target": 1485, "shards": [shard]})
    digest = sha256_file(path)
    active = args.run_root / "parallel/active_1485.json"
    monkeypatch.setattr(watcher.time, "sleep", lambda _: seq._write_json_once(active, {"plan_sha256": digest}))
    states = []
    status = lambda state, **_: states.append(state)
    assert watcher.wait_plan(args, 1485, ORIGINAL, status) == (path, digest, shard)
    assert states == ["WAITING_FOR_PLAN"]

    completion = args.run_root / "parallel" / digest / "original/completed.json"

    def launch(command, **_):
        assert args.extension_authorization.is_file()
        assert command[command.index("--extension-authorization") + 1] == str(args.extension_authorization)
        assert "--phase-one-review" not in command
        assert command.count("--stop-file") == 2
        seq._write_json_once(completion, {
            "target": 1485, "plan_sha256": digest, "shard": "original", "gpu_uuid": ORIGINAL,
            "seeds": shard["seeds"], "trajectories": 18, "test_truth_access_count": 0,
        })
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(watcher.time, "sleep", lambda _: args.extension_authorization.touch())
    monkeypatch.setattr(watcher.subprocess, "run", launch)
    watcher.dispatch(args, 1485, path, digest, shard, status)
    assert states[1:] == ["WAITING_FOR_PLAN_EVIDENCE", "RUNNING_SHARD_CHUNK", "SHARD_SEALED"]
