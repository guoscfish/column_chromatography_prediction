from pathlib import Path

import pytest

from src.qgeognn_al.active_learning_v2.sequential_runner import _json
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import parallel_seed_control as old
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import repartition_control as control
from studies.active_learning.numerical_al_v3_long_horizon_20261129.extension_contract import write_extension_authorization
from studies.active_learning.numerical_al_v3_long_horizon_20261129.tests.test_parallel_seed_control import (
    make_fit,
    put,
    sealed_phase_two,
    setup,
)


def attest(root, directory, declaration, first, last, complete):
    put(directory / "worker_contract.json", declaration)
    terminal = {}
    for route in sorted(control.route_keys(declaration["seeds"])):
        for number in range(first + 1, last + 1):
            source_budget = control.FIRST_BUDGET + (number - 1) * control.BATCH_SIZE
            source = control.fit_at(root, route, source_budget)
            destination = make_fit(root, route, source_budget + control.BATCH_SIZE)
            choice = put(source.with_name("selection_receipt.json"), {"source": route})
            reveal = put(source.with_name("reveal_receipt.json"), {"source": route})
            record = {
                **declaration, "trajectory": route, "source_round": number - 1, "destination_round": number,
                "source_fit_receipt_sha256": sha256_file(source),
            }
            filename = f"round_{number:02d}.json"
            intent = put(directory / "intents" / route / filename, record)
            put(directory / "round_receipts" / route / filename, {
                **record, "intent_sha256": sha256_file(intent), "fit_receipt_sha256": sha256_file(destination),
                "selection_receipt_sha256": sha256_file(choice), "reveal_receipt_sha256": sha256_file(reveal),
                "test_truth_access_count": 0,
            })
            terminal[route] = sha256_file(destination)
    if complete:
        n = len(declaration["seeds"])
        put(directory / "completed.json", {
            **declaration, "trajectories": len(terminal), "terminal_fit_receipts_sha256": terminal,
            **{key: value // len(control.SEEDS) * n for key, value in control.expected_fits(last).items()},
            "new_main_fits": len(terminal) * (last - first), "new_auxiliary_fits": 2 * n * (last - first),
            "test_truth_access_count": 0,
        })


def declaration(plan, digest, assignment, *, reassigned=False):
    worker = Path(control.__file__).with_name("repartition_l1485_worker.py" if reassigned else "parallel_seed_worker.py")
    record = {
        "plan_sha256": digest, "shard": assignment["name"], "gpu_uuid": assignment["gpu_uuid"],
        "target": 1485, "boundary_labels": plan["boundary_labels"], "seeds": assignment["seeds"],
        "worker_source_sha256": sha256_file(worker),
        "parity_receipt_sha256": assignment["qualification_sha256"] if reassigned else plan["parity_receipt_sha256"],
        "extension_authorization_sha256": plan["extension_authorization_sha256"],
    }
    if reassigned:
        record["parent_plan_sha256"] = plan["parent_plan_sha256"]
    return record


def make_third(second, folder):
    proof = _json(second)
    seeds = {
        seed: put(folder / f"seed_{seed}/seed_parity.json", _json(second.parent / f"seed_{seed}/seed_parity.json"))
        for seed in control.SEEDS
    }
    reference = put(folder / "reference_inputs.json", {
        "source_queue_sha256": proof["source_queue_sha256"], "plans": [_json(path)["source"] for path in seeds.values()],
    })
    return put(folder / "hardware_parity.json", {
        **proof, "gpu_uuid": control.THIRD_A100, "shared_program_sha256": control.SHARED_PROGRAM_SHA256,
        "program_sha256": sha256_file(Path(control.__file__).with_name("qualify_third_a100.py")),
        "formal_main_fits": 0, "reference_inputs_sha256": sha256_file(reference),
        "per_seed_receipts": {str(seed): sha256_file(path) for seed, path in seeds.items()},
    })


def parent_run(tmp_path):
    root, second, parent_path = setup(tmp_path)
    old_plan, _ = sealed_phase_two(root, second, tmp_path / "phase2")
    authorization = tmp_path / "extension.json"
    write_extension_authorization(root, old_plan.parent, authorization)
    parent_sha = old.build_plan(root, parent_path, second, 1005, 1485, extension_authorization=authorization)
    parent = _json(parent_path)
    for shard, last in zip(parent["shards"], (35, 36), strict=True):
        attest(root, root / "parallel" / parent_sha / shard["name"], declaration(parent, parent_sha, shard),
               21, last, complete=last == 36)
    third = make_third(second, tmp_path / "engineering_third")
    return root, parent_path, authorization, second, third


def test_append_only_cut_and_merge_preserves_parent_receipts(tmp_path, monkeypatch):
    root, parent, authorization, second, third = parent_run(tmp_path)
    plan = tmp_path / "repartition.json"
    assert control.verify_third_device(root, third) == control.THIRD_A100
    parent_pin = root / "parallel/active_1485.json"
    source_fit = control.fit_at(root, "random-887", 1453)
    parent_hashes = {file: sha256_file(file) for file in (parent, parent_pin, authorization, source_fit)}

    (source_fit.parent / "acquisition_artifacts").mkdir()
    with pytest.raises(RuntimeError, match="outgoing"):
        control.publish_plan(root, plan, parent, authorization, second, third, 1453)
    (source_fit.parent / "acquisition_artifacts").rmdir()
    assert not control.active_assignment(root).exists()
    digest = control.publish_plan(root, plan, parent, authorization, second, third, 1453)
    scope = _json(plan)
    folder = control.plan_root(root, digest)
    assert control.verify_published_plan(root, plan, parent, authorization, second, third) == (scope, digest)
    assert len(scope["boundary_fit_receipts_sha256"]) == 18
    assert [row["seeds"] for row in scope["shards"]] == [[157], [887], [2357]]
    assert [row["name"] for row in scope["shards"]] == list(control.NAMES)

    for child in scope["shards"]:
        attest(root, folder / child["name"], declaration(scope, digest, child, reassigned=True),
               35, 36, complete=True)
    checks = []
    monkeypatch.setattr(control, "audit_science", lambda *args: checks.append(args))
    result = control.aggregate(root, plan, parent, authorization, second, third)
    seal = _json(result)
    assert result.name == "phase_3_completed.json"
    assert (seal["main_fits"], seal["auxiliary_fits"], seal["trajectories"]) == (1005, 330, 30)
    assert (seal["new_main_fits"], seal["new_auxiliary_fits"]) == (450, 150)
    provenance = seal["parallel_seed_provenance"]
    assert provenance["plan_sha256"] == sha256_file(parent)
    assert provenance["repartition"]["plan_sha256"] == digest
    assert len(provenance["round_receipts_sha256"]["random-887"]) == 15
    assert len(checks) == 1 and len(checks[0][2]) == 30
    assert control.verify_published_segments(root, seal, authorization)["repartition_plan_sha256"] == digest
    assert all(sha256_file(path) == expected for path, expected in parent_hashes.items())

    intent = folder / "third_2357/intents/random-2357/round_36.json"
    original = _json(intent)
    intent.unlink()
    put(intent, {**original, "gpu_uuid": _json(second)["gpu_uuid"]})
    with pytest.raises(RuntimeError, match="round intent"):
        control.aggregate(root, plan, parent, authorization, second, third)
