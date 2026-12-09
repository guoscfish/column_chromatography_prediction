"""Leave out one of the four historical pilot batch types when fitting update scale."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from src.qgeognn_al.artifacts import sha256_file

from .linear_update_shrinkage import OUTPUT, PILOT, SOURCE, data_blocks
from .offline_adam import ARMS, score

STUDY = Path(__file__).resolve().parent


def coefficients(rows):
    base = data_blocks(rows, "baseline")
    linear = data_blocks(rows, "linear") - base
    actual = data_blocks(rows, "full") - base
    energy = np.square(linear).sum(axis=0)
    if np.min(energy) <= 0:
        raise ValueError("Expected a nonzero calibrated static update on each endpoint")
    return np.clip((linear * actual).sum(axis=0) / energy, 0, 1)


def analyze(output):
    started = time.perf_counter()
    original_path = OUTPUT / "receipt.json"
    original = json.loads(original_path.read_text())
    if sha256_file(SOURCE) != original["source_sha256"]:
        raise ValueError("The original calibration archive changed")
    table = pd.read_csv(SOURCE)
    data = table.loc[table.study.eq("Numerical V4") & table.budget.eq(333) & table.arm.isin(ARMS)]
    seeds = original["held_out_seeds"]
    seen = data.groupby(["seed", "arm"], sort=True)
    for seed in (PILOT, *seeds):
        cases = [seen.get_group((seed, arm)) for arm in ARMS]
        if any(len(rows) != 416 or rows.sample_id.duplicated().any()
               or rows.checkpoint_sha256.nunique() != 1
               or rows.outcome_checkpoint_sha256.nunique() != 1
               or rows.sample_id.tolist() != cases[0].sample_id.tolist()
               or not np.array_equal(data_blocks(rows, "baseline"), data_blocks(cases[0], "baseline"))
               for rows in cases):
            raise ValueError(f"Historical batches do not have identical fixed support for seed {seed}")
    pilot = data.loc[data.seed.eq(PILOT)]
    full_alpha = coefficients(pilot)
    if not np.allclose(full_alpha, [original["estimated_scale_by_endpoint"][x] for x in ("V1", "V2")],
                       rtol=1e-13, atol=1e-15):
        raise ValueError("Original four-type calibration did not replay")
    scales = {}
    scale_hashes = {}
    for seed in seeds:
        p = OUTPUT.parent / f"adam/seed_{seed}/context/context.json"
        c = json.loads(p.read_text())["contract"]["preprocessing"]["target_scales"]
        scales[seed] = np.array([c[endpoint] for endpoint in ("V1", "V2")])
        scale_hashes[str(seed)] = sha256_file(p)

    rows, coefficient_rows = [], []
    for omit in ("none", *ARMS):
        train = pilot if omit == "none" else pilot.loc[pilot.arm.ne(omit)]
        alpha = coefficients(train)
        coefficient_rows.append({"omit_pilot_type": omit, "training_cases": train.arm.nunique(),
                                 "V1_alpha": alpha[0], "V2_alpha": alpha[1]})
        for seed, arm in [(seed, arm) for seed in seeds for arm in ARMS]:
            f = seen.get_group((seed, arm))
            base, actual, linear, truth = [data_blocks(f, key) for key in ("baseline", "full", "linear", "truth")]
            raw = score(base, actual, linear, truth, scales[seed])
            calibrated = score(base, actual, base + alpha * (linear - base), truth, scales[seed])
            rows.append({
                "omit_pilot_type": omit, "seed": seed, "evaluation_arm": arm,
                "same_as_omitted": arm == omit, "zero_update_error": raw["zero_error"],
                "static_update_error": raw["update_error"], "calibrated_update_error": calibrated["update_error"],
                "error_change_to_zero": calibrated["update_error"] - raw["zero_error"],
                "error_change_to_static": calibrated["update_error"] - raw["update_error"],
                "raw_static_estimated_gain": raw["estimated_gain"],
                "calibrated_estimated_gain": calibrated["estimated_gain"], "actual_cold_gain": raw["cold_gain"],
            })
    cases = pd.DataFrame(rows)
    original_cases = pd.read_csv(OUTPUT / "paired_updates.csv").query('model == "pilot_shrunk"')
    matched = original_cases.merge(cases.query('omit_pilot_type == "none"'),
                                   left_on=["seed", "arm"], right_on=["seed", "evaluation_arm"],
                                   validate="one_to_one")
    if len(matched) != 16 or not np.allclose(matched.update_error, matched.calibrated_update_error, atol=1e-14):
        raise ValueError("Original 16-case results did not replay")
    ranked = []
    for (omit, seed), cases_in_menu in cases.groupby(["omit_pilot_type", "seed"], sort=False):
        before = cases_in_menu.raw_static_estimated_gain.to_numpy()
        predicted = cases_in_menu.calibrated_estimated_gain.to_numpy()
        actual = cases_in_menu.actual_cold_gain.to_numpy()
        arm_names = cases_in_menu.evaluation_arm.to_numpy()
        choice, best = int(np.argmax(predicted)), int(np.argmax(actual))
        ranked.append({
            "omit_pilot_type": omit, "seed": seed,
            "spearman": float(spearmanr(predicted, actual).statistic),
            "kendall": float(kendalltau(predicted, actual).statistic),
            "static_spearman": float(spearmanr(before, actual).statistic),
            "static_regret_nrmse": float(actual[best] - actual[int(np.argmax(before))]),
            "regret_nrmse": float(actual[best] - actual[choice]), "chosen_arm": arm_names[choice],
            "best_arm": arm_names[best], "selects_best": choice == best,
        })
    ranks = pd.DataFrame(ranked)
    summaries = []
    for omit, group in cases.groupby("omit_pilot_type", sort=False):
        same = group.loc[group.same_as_omitted]
        ranking = ranks.loc[ranks.omit_pilot_type.eq(omit)]
        summaries.append({
            "omit_pilot_type": omit, "cases": len(group),
            "beats_zero_count": int(group.error_change_to_zero.lt(0).sum()),
            "beats_static_count": int(group.error_change_to_static.lt(0).sum()),
            "median_calibrated_update_error": float(group.calibrated_update_error.median()),
            "median_change_to_zero": float(group.error_change_to_zero.median()),
            "rank_best_count": int(ranking.selects_best.sum()),
            "positive_rank_count": int(ranking.spearman.gt(0).sum()),
            "median_spearman": float(ranking.spearman.median()),
            "median_regret_nrmse": float(ranking.regret_nrmse.median()),
            "omitted_type_cases": len(same),
            "omitted_type_beats_zero_count": int(same.error_change_to_zero.lt(0).sum()),
            "omitted_type_median_change_to_zero": float(same.error_change_to_zero.median()) if len(same) else None,
        })
    summary = pd.DataFrame(summaries).merge(pd.DataFrame(coefficient_rows), on="omit_pilot_type",
                                           validate="one_to_one", sort=False)
    output.mkdir(parents=True, exist_ok=False)
    cases.to_csv(output / "paired_cases.csv", index=False)
    ranks.to_csv(output / "paired_ranks.csv", index=False)
    summary.to_csv(output / "sensitivity.csv", index=False)
    (output / "receipt.json").write_text(json.dumps({
        "source_sha256": sha256_file(SOURCE), "original_calibration_sha256": sha256_file(original_path),
        "original_case_sha256": sha256_file(OUTPUT / "paired_updates.csv"),
        "scales_context_sha256": scale_hashes, "script_sha256": sha256_file(Path(__file__)),
        "calibration_seed": PILOT, "test_seeds": seeds, "leave_out_pilot_types": list(ARMS),
        "development_truth_values_used_in_coefficient_fit": False,
        "evaluation_support": "archived 416-row checkpoint-development support, offline only",
        "new_gpu_fits": 0, "new_cpu_fits": 0, "current_U_truth_access": 0,
        "sealed_test_truth_access": 0, "selection_gate_changed": False,
        "wall_seconds": time.perf_counter() - started,
        "files_sha256": {item.name: sha256_file(item) for item in sorted(output.iterdir())},
    }, indent=2) + "\n")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    analyze(parser.parse_args().output)
