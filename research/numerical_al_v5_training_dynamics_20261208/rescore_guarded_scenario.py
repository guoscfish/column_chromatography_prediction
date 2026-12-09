"""Rescore the already frozen B32 menus using only older forecasts and public inputs."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file

from . import followup_worker as f
from .prequential_teacher_followup import OUTPUT as HISTORY, rolling_teacher_weight
from .scenario_rerank import rank_menu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirrored-inputs", type=Path, required=True)
    parser.add_argument("--archive-extract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    old_error_path = HISTORY / "forecast_errors.csv"
    old_errors = pd.read_csv(old_error_path)
    receipt = f.g.pilot.read(HISTORY / "receipt.json")
    if receipt["feedback_sha256"] != f.RECIPE["feedback_sha256"] or len(old_errors) != 32 * 6 * 5:
        raise RuntimeError("Older forecast errors do not bind the frozen N0 L525 feedback")
    cohort_path = args.mirrored_inputs / "cohort_seal.json"
    cohort = f.g.pilot.read(cohort_path)
    if cohort["frozen_config_sha256"] != sha256_file(f.CONFIG_PATH):
        raise RuntimeError("Cohort configuration mismatch")
    outcome = {}
    with threadpool_limits(2):
        for seed in f.SEEDS:
            root = args.mirrored_inputs / f"seed_{seed}"
            menu_path, input_path = root / "menu.json", root / "scenario_inputs.npz"
            menu = f.g.pilot.read(menu_path)
            if (sha256_file(menu_path) != cohort["menus"][str(seed)] or
                    menu["scenario_inputs_sha256"] != sha256_file(input_path)):
                raise RuntimeError("Public scorer inputs are not bound to the already frozen menu")
            previous = old_errors.loc[old_errors.seed.eq(seed)]
            if (len(previous) != 192 or previous.budget.max() >= f.BUDGET
                    or stable_hash(previous.sample_id.tolist()) != menu["feedback_audit"]["feedback_ids_sha256"]):
                raise RuntimeError("Use exactly the six previous N0 B32s")
            e0 = previous[["qgeognn_V1_error", "qgeognn_V2_error"]].to_numpy()
            e1 = previous[["ridge_teacher_V1_error", "ridge_teacher_V2_error"]].to_numpy()
            coefficient = rolling_teacher_weight([(e0 - e1, e0)])
            bank_path = (args.archive_extract / "trajectories_a100/rounds" / f"gradient_ivr32-{seed}/round_06"
                         / "acquisition_artifacts/gradient_bank.npy")
            if sha256_file(bank_path) != menu["source"]["bank_sha256"]:
                raise RuntimeError("Qualified archived gradient provenance differs")
            bank = np.load(bank_path, allow_pickle=False)
            with np.load(input_path, allow_pickle=False) as inputs:
                q50 = inputs["q50"] / inputs["scales"]
                teacher = inputs["teacher"] / inputs["scales"]
            adjusted = q50 + coefficient * (teacher - q50)
            cfg = f.RECIPE
            rankings = rank_menu(bank, f.BUDGET, {arm: menu["menu"][arm]["positions"] for arm in f.ARMS},
                                 q50, adjusted, menu["feedback_audit"]["covariance"],
                                 mean_mix=cfg["candidate_teacher_mean_mix"], endpoint_scale=cfg["endpoint_update_scale"])
            best = rankings["rankings"]["shrunken"][0]
            gain = rankings["scores"]["shrunken"][best]["gain"]
            outcome[str(seed)] = {"past_teacher_weight": coefficient.tolist(), "unrestricted_top": best,
                                  "max_expected_gain": gain, "guarded_choice": best if gain > 0 else "current_ivr",
                                  "scores": rankings["scores"]["shrunken"],
                                  "refit_results_or_current_candidate_labels_read": 0}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "guarded_scores.json"
    f.g.seq._write_json_once(path, {
        "cohort_sha256": sha256_file(cohort_path), "old_forecast_errors_sha256": sha256_file(old_error_path),
        "decision_rule": "use past-only endpoint blend; keep A0 when even the highest expected proxy gain is nonpositive",
        "scope": "secondary archived-menu scoring only; no additional selection, reveal or refit",
        "seed_results": outcome,
        "elapsed_seconds": time.perf_counter() - started,
    })
    print({seed: (row["unrestricted_top"], row["guarded_choice"], round(row["max_expected_gain"], 7))
           for seed, row in outcome.items()})


if __name__ == "__main__":
    main()
