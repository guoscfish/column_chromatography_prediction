from copy import deepcopy
from pathlib import Path

import pytest

from src.qgeognn_al.active_learning_v2.sequential_runner import _json, _write_json_once
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v3_long_horizon_20261129.extension_contract import write_extension_authorization
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import parallel_seed_control as control


def put(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_once(path, payload)
    return path


def make_fit(root, route, budget):
    method, seed = route.rsplit("-", 1)
    path = control.fit_at(root, route, budget)
    model = path.parent / "model/best.pt"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(f"{route}:{budget}".encode())
    digest = sha256_file(model)
    return put(path, {
        "method": method, "seed": int(seed), "round": control.round_number(budget), "active_labels": budget,
        "test_truth_access_count": 0, "reused_stage_a": False,
        "fit": {"checkpoint_sha256": digest, "test_labels_used_for_fit_or_checkpoint_selection": 0},
        "files": {"model/best.pt": digest}, "validation": {"all_outputs_finite": True},
    })


def evidence(root, out):
    frozen = _json(control.CONFIG)
    gpu = frozen["cuda"]["preferred_model"]
    original = frozen["cuda"]["preferred_uuid"]
    packages = {"torch": "genuine-version"}
    queue = put(root / "queue_contract.json", {
        "frozen_config_sha256": sha256_file(control.CONFIG),
        "test_truth_access_count": 0, "gpu_uuid": original, "gpu_model": gpu, "packages": packages,
    })
    reference = put(out / "reference_inputs.json", {"plans": []})
    delta = {"combined_normalized_rmse": 0.0, **{
        f"{endpoint}_{name}": 0.0 for endpoint in ("V1", "V2")
        for name in ("rmse_normalized", "mae_normalized", "r2")
    }}
    gate = control.parity_rules.metric_gate(delta, _json(control.parity_rules.CONFIG_FILE), "refit")
    rows = {}
    for seed in control.SEEDS:
        fit = make_fit(root, f"random-{seed}", 685)
        row = put(out / f"seed_{seed}/seed_parity.json", {
            "seed": seed, "source": {"seed": seed, "method": "random", "budget": 685,
                "round_receipts": {str(control.round_number(685)): {"fit_receipt_sha256": sha256_file(fit)}},
                "checkpoint_sha256": _json(fit)["fit"]["checkpoint_sha256"]},
            "seed_pass": True, "test_truth_access_count": 0, "newly_revealed_candidate_labels": 0,
            "fixed_checkpoint_delta": delta, "refit_delta": delta,
            "fixed_checkpoint_gate": gate, "refit_gate": gate, "own_history_gate": True,
            "refit_checkpoint_history_combined_abs_delta": 0,
        })
        rows[str(seed)] = sha256_file(row)
    return put(out / "hardware_parity.json", {
        "source_queue_sha256": sha256_file(queue), "v3_config_sha256": sha256_file(control.CONFIG),
        "config_sha256": control.parity_rules.CONFIG_SHA256, "gpu": gpu, "original_gpu_uuid": original,
        "gpu_uuid": control.SECOND_A100, "packages": packages, "device_capability": [8, 0],
        "deterministic_algorithms": True, "status": "PASS", "budget": 685, "seeds": list(control.SEEDS),
        "passed_seeds": list(control.SEEDS), "parity_refits": len(control.SEEDS),
        "newly_revealed_candidate_labels": 0, "test_truth_access_count": 0, "mean_absolute_combined_nrmse_delta": 0,
        "reference_inputs_sha256": sha256_file(reference), "per_seed_receipts": rows,
    })


def setup(tmp_path):
    root = tmp_path / "run"
    parity = evidence(root, tmp_path / "engineering")
    for route in control.route_keys(control.SEEDS):
        make_fit(root, route, 749)
    return root, parity, tmp_path / "published_plan.json"


def test_plan_requires_qualified_devices_and_a_clean_common_cut(tmp_path):
    root, parity, plan = setup(tmp_path)
    blocked = control.fit_at(root, "random-157", 749).with_name("reveal_receipt.json")
    put(blocked, {"sealed": True})
    with pytest.raises(RuntimeError, match="acquisition"):
        control.build_plan(root, plan, parity, 749, 813)
    assert not plan.exists()
    blocked.unlink()
    rejection = deepcopy(_json(parity))
    rejection["status"] = "NO_GO"
    rejected = put(parity.with_name("rejected.json"), rejection)
    with pytest.raises(RuntimeError, match="qualification"):
        control.build_plan(root, plan, rejected, 749, 813)
    digest = control.build_plan(root, plan, parity, 749, 813)
    assert digest == control.build_plan(root, plan, parity, 749, 813) == sha256_file(plan)
    assert _json(root / "parallel/active_813.json") == {"plan_sha256": digest}
    assert len(_json(plan)["boundary_fit_receipts_sha256"]) == 30
    assert [shard["seeds"] for shard in _json(plan)["shards"]] == [[157, 887, 2357], [6101, 12203]]


def seal_shards(root, plan_path):
    plan = _json(plan_path)
    target, boundary = plan["target"], plan["boundary_labels"]
    start, end = control.round_number(boundary), control.round_number(target)
    counts = control.expected_fits(end)
    sha = sha256_file(plan_path)
    worker = Path(control.__file__).with_name("parallel_seed_worker.py")
    for shard in plan["shards"]:
        directory = root / "parallel" / sha / shard["name"]
        routes = control.route_keys(shard["seeds"])
        identity = {
            "plan_sha256": sha, "shard": shard["name"], "gpu_uuid": shard["gpu_uuid"],
            "target": target, "boundary_labels": boundary, "seeds": shard["seeds"],
            "worker_source_sha256": sha256_file(worker), "parity_receipt_sha256": plan["parity_receipt_sha256"],
        }
        if "extension_authorization_sha256" in plan:
            identity["extension_authorization_sha256"] = plan["extension_authorization_sha256"]
        terminal = {}
        for route in routes:
            for number in range(start + 1, end + 1):
                prior = control.FIRST_BUDGET + (number - 1) * control.BATCH_SIZE
                source = control.fit_at(root, route, prior)
                destination = make_fit(root, route, prior + control.BATCH_SIZE)
                choice = put(source.with_name("selection_receipt.json"), {"source": route})
                validate = put(source.with_name("reveal_receipt.json"), {"source": route})
                prefix = {"trajectory": route, "source_round": number - 1, "destination_round": number,
                          "source_fit_receipt_sha256": sha256_file(source), **identity}
                name = f"round_{number:02d}.json"
                intent = put(directory / "intents" / route / name, prefix)
                put(directory / "round_receipts" / route / name, {
                    **prefix, "intent_sha256": sha256_file(intent), "fit_receipt_sha256": sha256_file(destination),
                    "selection_receipt_sha256": sha256_file(choice), "reveal_receipt_sha256": sha256_file(validate),
                    "test_truth_access_count": 0,
                })
            terminal[route] = sha256_file(destination)
        n_seeds = len(shard["seeds"])
        put(directory / "completed.json", {
            **identity, "trajectories": len(routes), "terminal_fit_receipts_sha256": terminal,
            **{name: value // len(control.SEEDS) * n_seeds for name, value in counts.items()},
            "new_main_fits": (end - start) * len(routes), "new_auxiliary_fits": (end - start) * n_seeds * 2,
            "test_truth_access_count": 0,
        })
    return root / "parallel" / sha


def test_aggregate_checks_both_hardware_bound_shards_before_publishing(tmp_path, monkeypatch):
    root, parity, plan = setup(tmp_path)
    control.build_plan(root, plan, parity, 749, 813)
    directory = seal_shards(root, plan)
    verifications = []
    monkeypatch.setattr(control, "audit_science", lambda *args: verifications.append(args))
    path = control.aggregate(root, plan, parity)
    record = _json(path)
    assert path.name == "phase_1_completed.json"
    assert (record["main_fits"], record["auxiliary_fits"], record["trajectories"]) == (375, 120, 30)
    assert len(verifications) == 1
    assert len(record["parallel_seed_provenance"]["round_receipts_sha256"]) == 30

    monkeypatch.setattr(control, "sha256_file",
                        lambda file: "0" * 64 if file.name == "parallel_seed_worker.py" else sha256_file(file))
    assert control.aggregate(root, plan, parity) == path
    assert _json(path) == record

    changed = directory / "replacement/round_receipts/random-6101/round_14.json"
    doc = _json(changed)
    changed.unlink()
    put(changed, {**doc, "gpu_uuid": _json(plan)["shards"][0]["gpu_uuid"]})
    with pytest.raises(RuntimeError, match="cross-GPU"):
        control.aggregate(root, plan, parity)


def sealed_phase_two(root, parity, source):
    old_plan = put(source / "plan_1005.json", {
        "frozen_config_sha256": sha256_file(control.CONFIG),
        "source_queue_sha256": sha256_file(root / "queue_contract.json"),
        "boundary_labels": 813, "target": 1005,
        "shards": [
            {"name": "original", "gpu_uuid": _json(parity)["original_gpu_uuid"], "seeds": list(control.SEEDS[:3])},
            {"name": "replacement", "gpu_uuid": _json(parity)["gpu_uuid"], "seeds": list(control.SEEDS[3:])},
        ],
    })
    plan_sha = sha256_file(old_plan)
    put(root / "parallel/active_1005.json", {"plan_sha256": plan_sha})
    terminal = {route: sha256_file(make_fit(root, route, 1005)) for route in control.route_keys(control.SEEDS)}
    completion = put(root / "phase_2_completed.json", {
        "target": 1005, "trajectories": 30, "test_truth_access_count": 0,
        **control.expected_fits(control.round_number(1005)), "terminal_fit_receipts_sha256": terminal,
        "parallel_seed_provenance": {"plan_sha256": plan_sha},
    })
    reports = source / "reports/sealed_L1005"
    artifacts = {name: sha256_file(put(reports / name, {})) for name in (
        "summary/phase_1_review.json", "mechanisms/mechanism_receipt.json", "phase_integrity.json",
        "compute_snapshot.json",
    )}
    put(reports / "handoff_report_receipt.json", {
        "terminal_labels": 1005, "terminal_methods": list(control.METHODS),
        "completion_sha256": sha256_file(completion), "frozen_config_sha256": sha256_file(control.CONFIG),
        "artifacts": artifacts,
    })
    return old_plan, completion


def test_extension_preserves_the_existing_cut_and_adds_only_authorized_rounds(tmp_path, monkeypatch):
    root, parity, plan = setup(tmp_path)
    prior_plan, prior_completion = sealed_phase_two(root, parity, tmp_path / "phase2")
    old_paths = (prior_plan, prior_completion, control.fit_at(root, "random-157", 1005))
    original_hashes = tuple(map(sha256_file, old_paths))
    authorization = tmp_path / "extension.json"
    authorization_hash = write_extension_authorization(root, prior_plan.parent, authorization)

    with pytest.raises(RuntimeError, match="extension authorization"):
        control.build_plan(root, plan, parity, 1005, 1485)
    assert not plan.exists() and not (root / "parallel/active_1485.json").exists()
    altered = put(tmp_path / "otherwise_valid.json", {**_json(authorization), "additional_fits": {"main_fits": 449}})
    with pytest.raises(RuntimeError, match="differs"):
        control.build_plan(root, plan, parity, 1005, 1485, extension_authorization=altered)
    digest = control.build_plan(root, plan, parity, 1005, 1485, extension_authorization=authorization)
    assert _json(plan)["extension_authorization_sha256"] == authorization_hash
    assert _json(plan)["shards"] == _json(prior_plan)["shards"]
    assert _json(root / "parallel/active_1485.json") == {"plan_sha256": digest}

    seal_shards(root, plan)
    checks = []
    monkeypatch.setattr(control, "audit_science", lambda *args: checks.append(args))
    result = control.aggregate(root, plan, parity, extension_authorization=authorization)
    sealed = _json(result)
    assert result.name == "phase_3_completed.json"
    assert sealed["extension_authorization_sha256"] == authorization_hash
    assert sealed["parallel_seed_provenance"]["plan_sha256"] == digest
    assert (sealed["main_fits"], sealed["auxiliary_fits"], sealed["trajectories"]) == (1005, 330, 30)
    assert (sealed["new_main_fits"], sealed["new_auxiliary_fits"]) == (450, 150)
    assert len(checks) == 1 and len(checks[0][2]) == 30
    assert all(len(values) == 15 for values in sealed["parallel_seed_provenance"]["round_receipts_sha256"].values())
    assert sha256_file(control.fit_at(root, "random-157", 1005)) == original_hashes[2]
    assert tuple(map(sha256_file, old_paths)) == original_hashes
