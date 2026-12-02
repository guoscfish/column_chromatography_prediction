import json

import pandas as pd
import pytest

from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v3_long_horizon_20261129 import write_reports as report


def build_summary(path, target):
    path.mkdir()
    points, batches = [], []
    for setup in report.CONFIG["methods"]:
        method, anchor = setup["id"], setup["start_labels"]
        for seed in report.SEEDS:
            for budget in range(report.START, target + 1, report.BATCH):
                index = (budget - report.START) // report.BATCH
                delta = 0.0
                if method == "gradient_ivr32" and index:
                    delta = -0.01 if budget <= 525 else 0.02
                points.append({"method": method, "seed": seed, "active_labels": budget,
                               report.SCORE: 0.8 - index * 0.015 + delta,
                               "new_main_fits": int(budget > anchor),
                               "main_fit_seconds": 35 if budget > anchor else 0,
                               "diagnostic_wall_seconds": 1.2,
                               "fit_receipt_sha256": f"{seed + budget:064x}"})
                if anchor <= budget < target:
                    batches.append({"method": method, "seed": seed, "active_labels": budget,
                                    "new_auxiliary_fits": 2 * int(method == "hybrid")})
    points = pd.DataFrame(points)
    auc, thresholds, paired = report.comparisons(points)
    for name, table in (("per_round", points), ("batches", batches), ("stage_aulc", auc),
                        ("thresholds", thresholds), ("paired_vs_hybrid", paired)):
        pd.DataFrame(table).to_csv(path / f"{name}.csv", index=False)
    return points


def build_mechanisms(path):
    path.mkdir()
    key = {"method": "gradient_ivr32", "seed": 157}
    rounds, pairs, response = [], [], []
    for budget in (429, 461, 493, 525, 813):
        row = {**key, "active_labels": budget}
        rounds.append({**row, "new_molecules": budget // 32, "distinct_molecules": 25,
                       "chemical_mean_reduction_fraction": 1 / budget, "latent_mean_reduction_fraction": 2 / budget,
                       "initial_risk": 1.0, "final_risk": 1 - 1 / budget,
                       "observed_development_nrmse_gain": 1 / budget})
        pairs.append({**row, "batch_to_L_pairs": 3, "batch_internal_pairs": 1})
        response.append({**row, "axis": "V/ul", "endpoint": "V1", "difference_mae_ml": 80 / budget,
                         "sign_accuracy_0p1ml": 0.5})
    tables = {"round_coverage": rounds, "strict_batch_pairs": pairs, "validation_local_response": response,
              "ensemble_quality": [], "support_overlap": []}
    digests = {}
    for name, rows in tables.items():
        artifact = path / f"{name}.csv"
        pd.DataFrame(rows).to_csv(artifact, index=False)
        digests[artifact.name] = sha256_file(artifact)
    (path / "mechanism_receipt.json").write_text(json.dumps({
        "frozen_config_sha256": sha256_file(report.CONFIG_PATH), "fits": 0, "new_label_reveals": 0,
        "test_truth_access_count": 0, "artifacts_sha256": digests,
        "counts": {name: len(rows) for name, rows in tables.items()},
    }))


def test_partial_keeps_denominator_and_refuses_corrupted_window(tmp_path):
    summary, output = (tmp_path / name for name in ("available", "reports"))
    build_summary(summary, 525)
    receipt = report.write_reports(summary, output)
    assert receipt["L813_trajectories"] == receipt["L1005_trajectories"] == 0
    assert "有限进度快照" in (output / "RESULTS.md").read_text()
    assert "缺少完整的 L813" in (output / "NEXT_STAGE_DECISION.md").read_text()
    paired = pd.read_csv(summary / "paired_vs_hybrid.csv")
    paired.loc[0, "delta_aulc_vs_hybrid"] = -0.8
    paired.to_csv(summary / "paired_vs_hybrid.csv", index=False)
    with pytest.raises(RuntimeError, match="actual curves"):
        report.write_reports(summary, output)


def test_full_receipt_and_reversal_use_matched_seeds(tmp_path):
    summary, mechanism, output = (tmp_path / name for name in ("available", "mechanism", "reports"))
    points = build_summary(summary, report.L1005)
    build_mechanisms(mechanism)
    final = points[points.active_labels.eq(report.L1005)]
    phase = tmp_path / "phase_2_completed.json"
    bind = {f"{row.method}-{row.seed}": row.fit_receipt_sha256 for row in final.itertuples(index=False)}
    phase.write_text(json.dumps({"target": report.L1005, "trajectories": report.TOTAL, "main_fits": 555,
                                 "auxiliary_fits": 180, "terminal_fit_receipts_sha256": bind,
                                 "test_truth_access_count": 0}))
    receipt = report.write_reports(summary, output, mechanism, phase)
    assert receipt["bound_completion"]["sha256"] == sha256_file(phase)
    assert (receipt["main_fits"], receipt["auxiliary_fits"]) == (555, 180)
    curves = pd.read_csv(output / "longitudinal_reversals.csv")
    switched = curves[(curves.scope == "stage_aulc") & (curves.method == "gradient_ivr32")
                      & (curves.reference == "hybrid") & curves.earlier_end_labels.eq(525)]
    assert switched.first_better_later_slower.tolist() == [5, 5]
    assert "V/ul | V1" in (output / "MECHANISM_ANALYSIS.md").read_text()
    assert pd.read_csv(output / "mechanism_associations.csv").spearman.notna().any()
    record = json.loads(phase.read_text())
    record["terminal_fit_receipts_sha256"]["hybrid-157"] = "f" * 64
    phase.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="completion marker"):
        report.write_reports(summary, output, mechanism, phase)
