import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.qgeognn_al.artifacts import sha256_file

from studies.active_learning.numerical_al_v5_comprehensive_20261209 import merge_residual_shards as merger
from studies.active_learning.numerical_al_v5_comprehensive_20261209 import resume_residual_subset as resume


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def test_subset_preflight_keeps_parent_and_rejects_reassignment(tmp_path, monkeypatch):
    root, diagnostics = tmp_path / "residual", tmp_path / "crossfit"
    qualification = {"gpu_uuid": "GPU-original", "packages": {"torch": "frozen"}}
    lease = tmp_path / "GPU-original/physical-gpu-0.lock"
    lease.parent.mkdir()
    lease.touch()
    parity = tmp_path / "parity.json"
    write(parity, {"status": "PASS"})
    qualification.update(lease_file=str(lease), hardware_parity_sha256=sha256_file(parity))
    fingerprint = {"frozen_config_sha256": "fixed", "code_sha256": {}, "stage_a_queue_sha256": "stage"}
    monkeypatch.setattr(resume, "binding", lambda _: fingerprint)
    contract = {**fingerprint, "task": "trajectory", "seeds": list(resume.SEEDS), "methods": list(resume.METHODS),
                "test_truth_access_count": 0, "qualified_device": qualification}
    parent = root / resume.PARENT_CONTRACT
    write(parent, contract)
    digest = sha256_file(parent)
    diagnostics_contract = diagnostics / "diagnostics_contract.json"
    write(diagnostics_contract, {**contract, "task": "diagnostics"})
    write(diagnostics / "diagnostics_complete.json", {
        "contract_sha256": sha256_file(diagnostics_contract), "formal_main_fits": 0, "test_truth_access_count": 0,
    })
    seed = resume.SEEDS[0]
    calibration = diagnostics / f"seed_{seed}/L333/compound"
    calibration.mkdir(parents=True)
    oof = calibration / "out_of_fold.csv"
    oof.write_text("frozen OOF")
    write(calibration / "crossfit_receipt.json", {"context_hash": "ctx", "source_receipt_sha256": "anchor",
                                                "OOF_csv_sha256": sha256_file(oof)})
    for method in resume.METHODS:
        write(root / "rounds" / f"{method}-{seed}" / "source.json", {
            "options": {"diagnostics": str(diagnostics)}, "context_hash": "ctx", "source_receipt_sha256": "anchor",
            "source_origin": "common", "seed": seed, "method": method, "round": 0, "active_labels": 333,
            "test_truth_access_count": 0,
        })
    args = SimpleNamespace(output=root, diagnostics=diagnostics, v3=tmp_path / "archive", stage_a=tmp_path / "stage",
                           anchor_root=tmp_path / "anchor", parent_contract_sha256=digest, seeds=[seed],
                           lease_file=lease, hardware_parity=parity)
    plan = resume.preflight(args)
    assert plan["seeds"] == [seed]
    assert plan["excluded_seeds"] == list(resume.SEEDS[1:])
    assert sha256_file(parent) == digest
    assert not (root / resume.SUBSET_CONTRACT).exists()
    assert not (root / resume.PARENT_COMPLETE).exists()
    write(root / resume.SUBSET_CONTRACT, {**plan, "seeds": list(resume.SEEDS[1:3])})
    with pytest.raises(RuntimeError, match="subset plan"):
        resume.preflight(args)
    parity.write_text("changed hardware receipt")
    with pytest.raises(RuntimeError, match="physical GPU"):
        resume.preflight(args)


def mock_report(root, mode, seeds):
    contract = {"task": "trajectory_subset" if mode == "continued" else "trajectory", "seeds": list(seeds),
                "methods": list(resume.METHODS), "qualified_device": {"gpu_uuid": f"GPU-{mode}", "packages": {},
                                                                    "hardware_parity_sha256": mode},
                "frozen_config_sha256": "frozen", "stage_a_queue_sha256": "stage", "code_sha256": {},
                "test_truth_access_count": 0}
    if mode == "continued":
        contract["excluded_seeds"] = [seed for seed in resume.SEEDS if seed not in seeds]
    ledger, terminal, points, coverage = {}, {}, [], []
    for seed in seeds:
        for method in resume.METHODS:
            key = f"{method}-{seed}"
            ledger[key] = {}
            for index in range(resume.LAST + 1):
                digest = f"{key}/{index}"
                row = {"method": method, "seed": seed, "round": index, "active_labels": 333 + 32 * index}
                ledger[key][index] = {"fit": digest}
                points.append({**row, "main_fit_count": int(index != 0), "fit_receipt_sha256": digest,
                               "combined_normalized_rmse": 0.8 - index * 0.01})
                spaces = ("latent", "chemical", "gradient") if index < resume.LAST else ("latent", "chemical")
                coverage.extend({**row, "space": space} for space in spaces)
            terminal[key] = digest
    write(root / "round_receipts.json", ledger)
    points = pd.DataFrame(points)
    points.to_csv(root / "rounds.csv", index=False)
    pd.DataFrame(coverage).to_csv(root / "coverage.csv", index=False)
    points[merger.KEYS].to_csv(root / "strict_validation_response.csv", index=False)
    points.loc[points["round"].lt(resume.LAST), merger.KEYS].to_csv(root / "strict_batch_pairs.csv", index=False)
    write(root / "report.json", {"mode": mode, "contract": contract, "test_truth_access_count": 0,
                                "hardware_parity_sha256": mode, "code_sha256": sha256_file(merger.__file__),
                                "terminal_fit_sha256": terminal,
                                "files": {name: sha256_file(root / name) for name in merger.REPORT_FILES}})


def test_combine_five_disjoint_seeds_and_refuses_overlap_or_tampering(tmp_path):
    a100, a800, output = (tmp_path / name for name in ("continued", "fresh", "merged"))
    mock_report(a100, "continued", resume.SEEDS[:2])
    mock_report(a800, "fresh", resume.SEEDS[2:])
    args = SimpleNamespace(report=[a100, a800], output=output, thresholds=[0.65])
    merger.combine(args)
    complete = merger.read(output / "merge_receipt.json")
    assert complete["round_points"] == 5 * 4 * 22
    assert complete["formal_main_fits"] == 5 * 4 * 21
    assert len(complete["seeds"]) == 5
    assert set(pd.read_csv(output / "paired_effects.csv").paired_seeds) == {5}

    overlapping = tmp_path / "overlap"
    mock_report(overlapping, "fresh", resume.SEEDS[1:])
    args.output = tmp_path / "reject"
    args.report = [a100, overlapping]
    with pytest.raises(ValueError, match="Duplicate"):
        merger.combine(args)
    args.report = [a100, a800]
    (a800 / "coverage.csv").write_text("changed")
    with pytest.raises(ValueError, match="Changed compact report file"):
        merger.combine(args)
    assert not args.output.exists()
