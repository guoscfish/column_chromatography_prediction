import json

import numpy as np
import pandas as pd
import pytest

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file

from studies.active_learning.numerical_al_v5_comprehensive_20261209.analyze_task_e import A0, HERE, analyze, uncertainty


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return sha256_file(path)


def build_shard(root):
    state = root / "seed_157/L333"
    state.mkdir(parents=True)
    entries, results = {}, {}
    values = [(A0, 1., .03), ("value_matched_latent", .995, .04), ("random", .5, .01)]
    values += [(f"other_{i}", v, .02 + .005 * v) for i, v in enumerate(np.linspace(.6, .9, 9))]
    contract = write(root / "run_contract.json", {
        "seeds": [157], "budgets": [333], "main_fits_cap": 12, "new_paid_llm_calls": 0, "sealed_test_label_access_count": 0,
        "protocol_sha256": sha256_file(HERE / "TASK_E_MENU_PROTOCOL.json"),
        "frozen_comprehensive_sha256": sha256_file(HERE / "FROZEN_CONFIG.json"),
        "hardware": {"gpu_uuid": "synthetic"}, "worker_code_sha256": "synthetic", "menu_code_sha256": "synthetic",
    })
    for i, (arm, proxy, _) in enumerate(values):
        positions = list(range(32 * i, 32 * (i + 1)))
        ids = [str(p) for p in positions]
        entries[arm] = {"ids": ids, "canonical_indices": positions, "positions": positions,
                        "ordered_ids_sha256": stable_hash(ids), "set_sha256": ids_hash(ids),
                        "full_current_u_gain": proxy, "ensemble_relative_gain": proxy,
                        "qbc_mean": 1., "latent_coverage_gain": {"mean": proxy, "max": proxy},
                        "chemical_coverage_gain": {"mean": proxy, "max": proxy},
                        "one_factor_pairs": [{"axis": "EA_fraction", "batch_to_L_pairs": i, "batch_internal_pairs": 0}],
                        "main_q50_endpoint_quantiles_ml": [[0., 0.], [1., 1.], [2., 2.]]}
    menu_sha = write(state / "menu.json", {"source": {"seed": 157, "budget": 333, "target_scales": [1., 2.]},
        "menu": entries, "files": {}, "design_audit": {"menu_wall_seconds": 2., "committee": {"effective_rank": 1.},
            "skipped_or_duplicated_designs": []}, "current_U_truth_access_count": 0,
        "development_truth_used_for_acquisition": False, "sealed_test_label_access_count": 0})
    cohort = write(root / "pre_reveal_cohort.json", {"contract_sha256": contract, "menus": {"157:333": menu_sha}})
    source_prediction = write(state / "source_validation_predictions.npy", [1.])
    before = {"combined_normalized_rmse": .6, "all_outputs_finite": True,
              **{f"V{i}_{metric}": .7 for i in (1, 2) for metric in ("rmse", "mae", "r2")}}
    for arm, _, gain in values:
        dest = state / arm
        entry = entries[arm]
        reveal = write(dest / "reveal.json", {"cohort_sha256": cohort, "menu_sha256": menu_sha,
            "selected_ids_sha256": entry["ordered_ids_sha256"], "sealed_test_label_access_count": 0,
            "access": {"purpose": "after_acquisition_fit", "requested_rows": 32, "acquisitions_frozen": True,
                       "requested_ids_hash": ids_hash(entry["ids"]), "roles": "u0"}})
        fit = write(dest / "fit/best.pt", [2.])
        prediction = write(dest / "validation_predictions.npy", [3.])
        after = {**before, "combined_normalized_rmse": .6 - gain, "V1_rmse": .7 - gain, "V2_rmse": .7 - 2 * gain}
        results[arm] = write(dest / "result.json", {"arm": arm, "seed": 157, "source_budget": 333,
            "menu_sha256": menu_sha, "selected_ids_sha256": entry["ordered_ids_sha256"], "member": 0, "new_refits": 1,
            "sealed_test_label_access_count": 0, "outcome_checkpoint_sha256": fit, "validation_predictions_sha256": prediction,
            "files": {"reveal.json": reveal, "fit/best.pt": fit, "validation_predictions.npy": prediction},
            "condition_response": [], "formal_before": before, "formal_after": after, "formal_nrmse_gain": gain,
            "training_seconds": 12., "best_epoch": 10, "epochs_run": 20})
    complete = write(state / "complete.json", {"seed": 157, "source_budget": 333, "arm_files": results,
        "source_validation_predictions_sha256": source_prediction, "completed_refits": 12, "sealed_test_label_access_count": 0})
    write(root / "run_completion.json", {"run_contract_sha256": contract, "pre_reveal_cohort_sha256": cohort,
        "completed_menu_receipts": {"157:333": complete}, "main_fits": 12, "sealed_test_label_access_count": 0, "new_llm_calls": 0})


def test_analysis_uses_only_sealed_states_and_reports_pairs(tmp_path):
    shard, out = tmp_path / "input", tmp_path / "analysis"
    build_shard(shard)
    receipt = analyze([shard], out)
    assert receipt["counterfactual_fits"] == 12
    assert len(receipt["required_states_excluded_or_pending"]) == 14
    matched = pd.read_csv(out / "ivr_matched_pairs.csv")
    controlled = matched.loc[matched.is_designed_matched_vs_A0].iloc[0]
    assert controlled.strict_within_one_percent
    assert controlled.absolute_gain_gap_combined == pytest.approx(.01)
    assert controlled.absolute_gain_gap_V2 == pytest.approx(.01)
    diagnostics = pd.read_csv(out / "proxy_diagnostics.csv")
    qbc = diagnostics.loc[diagnostics.signal.eq("qbc")].iloc[0]
    assert qbc.pairs_comparable == 0 and qbc.proxy_tied_pairs == 66 and np.isnan(qbc.spearman)
    headroom = pd.read_csv(out / "finite_headroom.csv")
    assert set(headroom.best_empirical_menu_arm) == {"value_matched_latent"}
    assert headroom.finite_menu_headroom.tolist() == pytest.approx([.01, .01, .01])
    (shard / "run_completion.json").unlink()
    with pytest.raises(FileNotFoundError, match="completed Task E shard"):
        analyze([shard], out)
    assert analyze([shard], out, include_complete_states=True)["states_complete"] == 1
    checkpoint = shard / "seed_157/L333/random/fit/best.pt"
    checkpoint.write_text("tampered")
    with pytest.raises(ValueError, match="Broken Task E artifact seal"):
        analyze([shard], out, include_complete_states=True)


def test_uncertainty_tracks_seed_denominator():
    assert uncertainty([1, np.nan])["seed_bootstrap_p025"] is None
    assert uncertainty([0., 1., 2.])["mean"] == 1
    assert uncertainty([1., 1., 1.])["seed_bootstrap_p025"] == 1
