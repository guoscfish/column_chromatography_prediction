import json

import pandas as pd
import pytest

from src.qgeognn_al.artifacts import sha256_file

from studies.active_learning.numerical_al_v3_long_horizon_20261129 import compute_snapshot, phase_integrity
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import report_extension as report


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return sha256_file(path)


def test_l1005_outgoing_work_belongs_to_the_extension(tmp_path, monkeypatch):
    config = json.loads(compute_snapshot.CONFIG_PATH.read_text())
    config["methods"] = [item for item in config["methods"] if item["id"] == "hybrid"]
    config["methods"][0]["start_labels"] = 1005
    config["seeds"] = [157]
    config_path = tmp_path / "config.json"
    write(config_path, config)
    monkeypatch.setattr(compute_snapshot, "CONFIG_PATH", config_path)
    monkeypatch.setattr(compute_snapshot, "verify_extension_authorization", lambda *args: "authorized")
    for index, budget in ((21, 1005), (22, 1037)):
        directory = tmp_path / "rounds" / "hybrid-157" / f"round_{index}"
        identity = {"method": "hybrid", "seed": 157, "round": index, "active_labels": budget,
                    "test_truth_access_count": 0}
        fit = write(directory / "fit_receipt.json", {
            **identity, "reused_stage_a": index == 21, "fit": {"training_seconds": 70}, "fit_wall_seconds": 83,
            "diagnostic_wall_seconds": 1, "training_timing": {"peak_allocated_cuda_bytes": 850},
        })
        if index == 21:
            write(directory / "selection_receipt.json", {
                **identity, "fit_receipt_sha256": fit,
                "auxiliary_fits": [{"reused": False, "training_seconds": 32} for _ in range(2)],
                "elapsed_seconds": 75,
            })
    old = compute_snapshot.collect(tmp_path, 1005)
    extended = compute_snapshot.collect(tmp_path, 1485, extension_authorization=tmp_path / "authorization.json")
    assert old["by_method"] == extended["by_method"][:1]
    assert extended["phase_3_counts"] == {"main_fits": 1, "auxiliary_fits": 2, "reused_start_fits": 0}
    assert extended["by_method"][-1]["instrumented_pipeline_wall_seconds"] == 159


def test_report_full_scope_and_immutable_parent(tmp_path, monkeypatch):
    root, output, control = (tmp_path / name for name in ("run", "output", "control"))
    parent = control / "reports/sealed_L1005"
    summary = parent / "summary"
    summary.mkdir(parents=True)
    points, picks, terminals, old_terminals = [], [], {}, {}
    for method in report.METHODS:
        for seed in report.SEEDS:
            key, first = f"{method}-{seed}", report.starting_round(method)
            for index in range(report.EXTENSION_ROUND + 1):
                labels = report.START + index * report.BATCH
                score = 0.8 - 0.01 * index - 0.001 * (method == "gradient_ivr32")
                if labels <= report.EXTENSION_BOUNDARY:
                    fit_sha = f"{seed + labels:064x}"
                    points.append({"method": method, "seed": seed, "active_labels": labels, report.SCORE: score,
                                   "new_main_fits": int(index > first), "fit_receipt_sha256": fit_sha})
                    if labels == report.EXTENSION_BOUNDARY:
                        old_terminals[key] = fit_sha
                    elif index >= first:
                        picks.append({"method": method, "seed": seed, "active_labels": labels,
                                      "new_auxiliary_fits": 2 * (method == "hybrid")})
                else:
                    route = root / "rounds" / key
                    fit_sha = write(route / f"round_{index:02d}" / "fit_receipt.json", {
                        "active_labels": labels, "test_truth_access_count": 0, "validation": {report.SCORE: score},
                        "fit": {"checkpoint_sha256": "checkpoint", "training_seconds": 1.0},
                    })
                    write(route / f"round_{index - 1:02d}" / "selection_receipt.json", {
                        "auxiliary_fits": [{"training_seconds": 1.0}] * (2 * (method == "hybrid")),
                        "outgoing_ids": list(range(32)),
                    })
                    if labels == report.EXTENSION_TARGET:
                        terminals[key] = fit_sha
    pd.DataFrame(points).to_csv(summary / "per_round.csv", index=False)
    pd.DataFrame(picks).to_csv(summary / "batches.csv", index=False)
    source_sha = write(root / "phase_2_completed.json", {"terminal_fit_receipts_sha256": old_terminals})
    source_artefacts = {f"summary/{p.name}": sha256_file(p) for p in summary.iterdir()}
    seal_sha = write(parent / "handoff_report_receipt.json", {"artifacts": source_artefacts, "test_truth_access_count": 0})
    auth = tmp_path / "authorize.json"
    auth_sha = write(auth, {"source_control": str(control), "source_completion_sha256": source_sha,
                            "source_report_receipt_sha256": seal_sha})
    completion = {"target": 1485, "trajectories": 30, "test_truth_access_count": 0, "main_fits": 1005,
                  "auxiliary_fits": 330, "new_main_fits": 450, "new_auxiliary_fits": 150,
                  "terminal_fit_receipts_sha256": terminals}
    complete_sha = write(root / "phase_3_completed.json", completion)
    monkeypatch.setattr(phase_integrity, "audit_phase", lambda *args, **kwargs: {
        **completion, "round_states": 1035, "status": "PASS", "completion_sha256": complete_sha,
        "extension_authorization_sha256": auth_sha, "source_completion_sha256": source_sha,
    })
    cost = compute_snapshot.Cost(main_fits=75)
    monkeypatch.setattr(compute_snapshot, "collect", lambda *args, **kwargs: {
        "counts": {"main_fits": 1005, "auxiliary_fits": 330, "reused_start_fits": 30},
        "phase_3_counts": {"main_fits": 450, "auxiliary_fits": 150, "reused_start_fits": 0},
        "by_method": [{"method": method, "phase": "phase_3", **vars(cost)} for method in report.METHODS],
    })
    monkeypatch.setattr(report, "read_report_seal", lambda *_: report.read_json(parent / "handoff_report_receipt.json"))
    monkeypatch.setattr(report.analyze_mechanisms, "analyze", lambda *args, **kwargs: {"counts": {"round_coverage": 1035}})
    monkeypatch.setattr(report.write_reports, "load_mechanisms", lambda *args, **kwargs: ({}, {}))
    receipt = report.write_extension_report(root, output, auth)
    assert (receipt["sealed_curve_rows"], receipt["sealed_acquisition_rows"]) == (1110, 1005)
    assert all(sha256_file(output / name) == digest for name, digest in receipt["artifacts_sha256"].items())
    assert all(sha256_file(parent / name) == digest for name, digest in source_artefacts.items())
    points = pd.read_csv(output / "per_round.csv")
    assert len(points[points.active_labels.eq(1005)]) == len(points[points.active_labels.eq(1485)]) == 30
    paired = pd.read_csv(output / "paired_summary.csv")
    late = paired[paired.from_labels.eq(1005) & paired.to_labels.eq(1485)]
    assert late.n_paired_seeds.tolist() == [5] * 5
    assert late.loc[late.method.eq("gradient_ivr32"), "aulc_delta_mean"].iloc[0] == pytest.approx(-0.001)
    assert late.loc[late.method.eq("gradient_ivr32"), "aulc_wins"].iloc[0] == 5
    with pytest.raises(RuntimeError, match="overlaps a sealed input"):
        report.write_extension_report(root, parent, auth)
