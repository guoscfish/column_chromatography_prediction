"""Read-only policy and crash-recovery checks for parallel whole-seed V3 work."""

from contextlib import ExitStack
import json
from types import SimpleNamespace

import pytest

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import parallel_seed_worker as worker


ORIGINAL = "GPU-d7f510b8-0381-d595-9a74-3e331f9c4b32"
SECOND = "GPU-87cabcd1-0000-0000-0000-000000000000"


def test_whole_seed_roster_and_phase_counts():
    plan = {
        "schema_version": 1, "boundary_labels": 781, "target": 813,
        "shards": [{"name": "original", "seeds": list(worker.SEEDS[:3]), "gpu_uuid": ORIGINAL},
                   {"name": "replacement", "seeds": list(worker.SEEDS[3:]), "gpu_uuid": SECOND}],
        "boundary_fit_receipts_sha256": dict.fromkeys(worker.ROUTES, None),
    }
    roster = worker.verify_plan_roster(plan, ORIGINAL, SECOND)
    assert len(roster["original"]["seeds"]) == 3
    assert worker.counts(worker.SEEDS, 15) == (375, 120)
    assert worker.counts(worker.SEEDS[3:], 21) == (222, 72)
    assert len(list(worker.jobs(worker.SEEDS[3:], 14, 15))) == 12
    plan["shards"][1]["seeds"][-1] = 157
    with pytest.raises(RuntimeError, match="whole-seed partition"):
        worker.verify_plan_roster(plan, ORIGINAL, SECOND)


def test_shared_worker_lock_excludes_legacy_exclusive_lock(tmp_path):
    lock = tmp_path / ".worker.lock"
    with ExitStack() as first, ExitStack() as second, ExitStack() as legacy:
        worker.exclusive(first, lock, mode=worker.fcntl.LOCK_SH)
        worker.exclusive(second, lock, mode=worker.fcntl.LOCK_SH)
        with pytest.raises(worker.Busy):
            worker.exclusive(legacy, lock)
    worker.pin_plan(tmp_path, 813, "immutable-A")
    worker.pin_plan(tmp_path, 813, "immutable-A")
    with pytest.raises(RuntimeError, match="mismatched"):
        worker.pin_plan(tmp_path, 813, "immutable-B")


def test_extension_contract_requires_authorization_and_published_plan(tmp_path, monkeypatch):
    args = SimpleNamespace(output=tmp_path, plan=tmp_path / "plan_1485.json", stage_a=tmp_path,
                           parity=tmp_path / "parity.json", shard="original", phase_one_review=None,
                           extension_authorization=tmp_path / "authorization.json")
    queue = tmp_path / "queue_contract.json"
    seq._write_json_once(queue, {"gpu_uuid": ORIGINAL})
    shards = [{"name": "original", "seeds": list(worker.SEEDS[:3]), "gpu_uuid": ORIGINAL},
              {"name": "replacement", "seeds": list(worker.SEEDS[3:]), "gpu_uuid": SECOND}]
    seq._write_json_once(args.extension_authorization, {"shards": shards})
    seq._write_json_once(args.plan, {
        "schema_version": 1, "boundary_labels": 1005, "target": 1485, "shards": shards,
        "source_queue_sha256": sha256_file(queue), "frozen_config_sha256": sha256_file(worker.CONFIG),
        "parity_receipt_sha256": "local-proof", "phase_1_review_sha256": None,
        "boundary_fit_receipts_sha256": dict.fromkeys(worker.ROUTES, None),
        "extension_authorization_sha256": sha256_file(args.extension_authorization),
    })
    monkeypatch.setattr(worker, "verify_release", lambda *unused: {})
    monkeypatch.setattr(worker, "verify_parity", lambda *unused: {"gpu_uuid": SECOND})
    monkeypatch.setattr(worker, "verify_boundary", lambda *unused: None)
    monkeypatch.setattr(worker, "verify_extension_authorization", lambda _, path: sha256_file(path))

    with pytest.raises(RuntimeError, match="has not been published"):
        worker.load_contract(args)
    worker.pin_plan(args.output, 1485, sha256_file(args.plan))
    assert worker.load_contract(args)[-1] == shards[0]

    other_shards = [{**shards[0], "seeds": [157, 887, 6101]}, {**shards[1], "seeds": [2357, 12203]}]
    args.extension_authorization.write_text(json.dumps({"shards": other_shards}))
    with pytest.raises(RuntimeError, match="authorized extension or L1005 shard ownership"):
        worker.load_contract(args)


def test_extension_budget_uses_existing_b32_rules_and_restores_original_caps():
    budget = worker.sequential_protocol.label_budget
    rand = worker.sequential_acquisition
    ids = [f"sample-{i}" for i in range(2997)]
    permutation = rand.deterministic_random_permutation(ids, 157)
    index = (worker.EXTENSION_ROUND - 1) * worker.BATCH_SIZE
    remaining = set(permutation[index:])
    pool = [value for value in ids if value in remaining]
    with pytest.raises(ValueError, match="outside the frozen budget"):
        budget(1485)
    with pytest.raises(ValueError, match="acquisition_round"):
        rand.random_round_batch(ids, pool, 157, worker.EXTENSION_ROUND)
    with worker.extension_budget_scope():
        assert budget(1485)["active_label_count"] == 1485
        assert worker.seq.label_budget(1037)["active_label_count"] == 1037
        assert worker.cuda.random_round_batch(ids, pool, 157, worker.EXTENSION_ROUND) == permutation[index:index + 32]
        with pytest.raises(ValueError, match="outside the frozen budget"):
            budget(1517)
        with pytest.raises(ValueError, match="acquisition_round"):
            rand.random_round_batch(ids, pool, 157, worker.EXTENSION_ROUND + 1)
    with pytest.raises(ValueError, match="outside the frozen budget"):
        budget(1485)
    with pytest.raises(ValueError, match="acquisition_round"):
        rand.random_round_batch(ids, pool, 157, worker.EXTENSION_ROUND)


def test_recovery_refuses_unattributed_sealed_fit_and_binds_artifacts(tmp_path):
    run = tmp_path / "run"
    directory = run / "parallel" / "plan" / "original"
    route = "random-157"
    origin = worker.fit_path(run, route, 14)
    destination = worker.fit_path(run, route, 15)
    seq._write_json_once(origin, {"round": 14})
    seq._write_json_once(destination, {"round": 15})
    seq._write_json_once(origin.parent / "selection_receipt.json", {"round": 14})
    seq._write_json_once(origin.parent / "reveal_receipt.json", {"round": 14})
    declaration = {"plan_sha256": "p", "shard": "original", "gpu_uuid": ORIGINAL}
    with pytest.raises(RuntimeError, match="no operation"):
        worker.check_existing_operations(run, directory, route, 14, 15, declaration)
    intent = worker.sidecar_path(directory, "intents", route, 15)
    seq._write_json_once(intent, worker.intent(run, route, 15, declaration))
    worker.check_existing_operations(run, directory, route, 14, 15, declaration)
    worker.record_finished(run, directory, route, 15, declaration)
    receipt = seq._json(worker.sidecar_path(directory, "round_receipts", route, 15))
    assert receipt["intent_sha256"] == sha256_file(intent)
    assert receipt["fit_receipt_sha256"] == sha256_file(destination)
    assert receipt["test_truth_access_count"] == 0
    destination.write_text("mutated")
    with pytest.raises(RuntimeError, match="mismatched"):
        worker.record_finished(run, directory, route, 15, declaration)


@pytest.mark.parametrize("boundary,target", [(781, 813), (1005, 1485)])
def test_run_chunk_repairs_interrupted_fit_and_seals_once(tmp_path, monkeypatch, boundary, target):
    run = tmp_path / "run"
    directory = run / "parallel" / "plan" / "original"
    seeds = [157]
    start = worker.ordinal(boundary)
    end = worker.ordinal(target)
    plan = {
        "boundary_labels": boundary, "target": target,
        "shards": [{"name": "original", "seeds": seeds}, {"name": "replacement", "seeds": [6101]}],
    }
    declaration = {"shard": "original", "gpu_uuid": ORIGINAL}
    for method in worker.METHODS:
        source = worker.fit_path(run, f"{method}-157", start)
        seq._write_json_once(source, {"round": start})
    resumed = "gradient_ivr32-157"
    source = worker.fit_path(run, resumed, start)
    seq._write_json_once(source.parent / "selection_receipt.json", {"id": "sealed"})
    seq._write_json_once(source.parent / "reveal_receipt.json", {"id": "sealed"})
    seq._write_json_once(worker.sidecar_path(directory, "intents", resumed, start + 1),
                         worker.intent(run, resumed, start + 1, declaration))

    class FakeTrajectory:
        def __init__(self, method, context, _path, _anchor, _admitted):
            self.id = f"{method}-{context.seed}"
            self.round = start + 1 if self.id == resumed else start
            self.main_fits = start - worker.starting_round(method)
            self.auxiliary_fits = 2 * (start - worker.starting_round(method)) if method == "hybrid" else 0
            self.run_fit_seconds = 0
            self.labeled = range(boundary)

        @property
        def directory(self):
            return worker.fit_path(run, self.id, self.round).parent

        def restore(self, restored_target):
            assert restored_target == end

        def fit_current(self):
            seq._write_json_once(self.directory / "fit_receipt.json", {"round": self.round})
            self.labeled = range(333 + 32 * self.round)
            return {"training_timing": {"training_validation_checkpoint_seconds": 1}}

        def step(self):
            assert not (self.id == resumed and self.round == start)
            seq._write_json_once(self.directory / "selection_receipt.json", {"round": self.round})
            seq._write_json_once(self.directory / "reveal_receipt.json", {"round": self.round})
            if self.id.startswith("hybrid-"):
                self.auxiliary_fits += 2
            self.round += 1
            self.main_fits += 1
            self.fit_current()

        def progress(self):
            return {"main_fits": self.main_fits, "auxiliary_fits": self.auxiliary_fits}

    monkeypatch.setattr(worker, "Trajectory", FakeTrajectory)
    monkeypatch.setattr(worker.seq, "SequentialSeedContext", lambda seed, *_: SimpleNamespace(seed=seed))
    monkeypatch.setattr(worker, "formal_partition", lambda seed: seed)
    monkeypatch.setattr(worker, "admit_trajectory", lambda *_: {})
    args = SimpleNamespace(output=run, anchor_root=run, stage_a=run, limit_peer_lead=False,
                           stop_after_main_fits=None, stop_file=[])
    assert worker.run_chunk(args, plan, {"gpu_uuid": ORIGINAL, "packages": {}},
                            plan["shards"][0], directory, declaration) == 0
    sealed = seq._json(directory / "completed.json")
    assert sealed["new_main_fits"] == 6 * (end - start) and sealed["new_auxiliary_fits"] == 2 * (end - start)
    assert len(sealed["terminal_fit_receipts_sha256"]) == 6
    assert worker.sidecar_path(directory, "round_receipts", resumed, start + 1).is_file()
    assert worker.fit_path(run, resumed, end).is_file()
    assert not worker.fit_path(run, resumed, end + 1).parent.exists()
