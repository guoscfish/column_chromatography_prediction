"""Estimate next-round optimization variability on preselected E2 batches."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.evaluation.point import point_metrics
from ..numerical_al_v2_20261127 import run_cuda as cuda
from ..numerical_al_v2_20261127.states import PREREG, load_model
from ..numerical_al_v3_long_horizon_20261129 import admission, run_v3
from .analyze_task_e import verify_files
from .runtime import add_device_arguments, qualified_device

SEEDS = (157, 2357)
BUDGETS = (333, 653, 1005)
ARMS = ("current_ivr", "random")
MEMBERS = (1, 2)


def fit_case(args, context, budget, terminal, cohort):
    root = args.shard / f"seed_{context.seed}" / f"L{budget}"
    key = f"{context.seed}:{budget}"
    menu_path = root / "menu.json"
    if (sha256_file(root / "complete.json") != terminal["completed_menu_receipts"][key]
            or sha256_file(menu_path) != cohort["menus"][key]):
        raise RuntimeError("Task E repeat input differs from the terminal shard seal")
    complete = seq._json(root / "complete.json")
    menu = seq._json(menu_path)
    verify_files(root, menu["files"])
    current = np.load(root / "labeled_canonical_indices.npy", allow_pickle=False)
    pool = np.load(root / "unlabeled_canonical_indices.npy", allow_pickle=False)
    initial = context.roles["l0"]
    identity = menu["source"]
    if (len(current) != budget or not np.array_equal(current[:len(initial)], initial)
            or identity["ordered_labeled_sha256"] != stable_hash(context.ids(current))
            or identity["ordered_pool_sha256"] != stable_hash(context.ids(pool))):
        raise RuntimeError("E2 repeat must use the exact frozen support")
    valid = context.roles["validation"]
    rows = []
    for arm in ARMS:
        result_path = root / arm / "result.json"
        digest = sha256_file(result_path)
        result = seq._json(result_path)
        entry = menu["menu"][arm]
        if (digest != complete["arm_files"][arm] or result["menu_sha256"] != sha256_file(menu_path)
                or result["selected_ids_sha256"] != stable_hash(entry["ids"])
                or result["sealed_test_label_access_count"]):
            raise RuntimeError("E2 repeat lacks a matching completed main fit")
        picked = pool[run_v3.b32_positions(entry["ids"], context.ids(pool))]
        train = np.r_[current, picked]
        store = context.new_method_store()
        acquired = context.ids(train[len(initial):])
        store.freeze_acquisitions(acquired)
        truth = np.vstack((context.l0_truth, store.reveal(acquired, "after_acquisition_fit")))
        base = {"seed": context.seed, "source_budget": budget, "arm": arm, "outcome_receipt_sha256": digest}
        rows.append({**base, "member": 0, "combined_normalized_rmse": result["formal_after"]["combined_normalized_rmse"],
                     "seconds": 0.0, "checkpoint_sha256": result["outcome_checkpoint_sha256"]})
        for member in MEMBERS:
            runtime = args.output / f"seed_{context.seed}/L{budget}/{arm}/member_{member}"
            if cuda.fit_recovery_status(runtime) == "partial":
                run_v3.seal_attempt(runtime, args.output / "attempts" / f"{context.seed}-{budget}-{arm}",
                                    "partial_E2_repeat")
            fit = context.fit(method=f"e2_repeat_{arm}", round_index=(budget - 333) // 32 + 1,
                              labeled_indices=train, labeled_truth=truth, member=member, runtime=runtime,
                              prediction_indices=valid)
            model = load_model(runtime / "best.pt", fit["checkpoint_state_hash"])
            metric = point_metrics(context.validation_truth, cuda.predict(model, context, valid),
                                   context.preprocessing["target_scales"])
            rows.append({**base, "member": member, "combined_normalized_rmse": metric["combined_normalized_rmse"],
                         "seconds": fit["training_seconds"], "checkpoint_sha256": fit["checkpoint_sha256"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_device_arguments(parser)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.shard.resolve()) or args.shard.resolve().is_relative_to(args.output.resolve()):
        parser.error("Repeat outputs and whole primary shard must be independent")
    completion = args.shard / "run_completion.json"
    terminal = seq._json(completion)
    cohort_path = args.shard / "pre_reveal_cohort.json"
    if (terminal["sealed_test_label_access_count"]
            or terminal["pre_reveal_cohort_sha256"] != sha256_file(cohort_path)
            or terminal["run_contract_sha256"] != sha256_file(args.shard / "run_contract.json")):
        raise RuntimeError("Task E primary shard has a seal or label access mismatch")
    cohort = seq._json(cohort_path)
    with qualified_device(args) as hardware:
        args.output.mkdir(parents=True, exist_ok=True)
        seq._write_json_once(args.output / "contract.json", {
            "primary_shard_sha256": sha256_file(completion), "seeds": list(SEEDS), "budgets": list(BUDGETS),
            "arms": list(ARMS), "repeat_members": list(MEMBERS), "hardware": hardware,
            "qualification": "optimization-sensitivity experiment, outside formal member 0 results",
        })
        records = []
        for seed in SEEDS:
            context = seq.SequentialSeedContext(seed, admission.formal_partition(seed),
                                               args.output / "contexts" / str(seed), PREREG)
            for budget in BUDGETS:
                records.extend(fit_case(args, context, budget, terminal, cohort))
        points = pd.DataFrame(records)
        differences = points.pivot(index=["seed", "source_budget", "member"], columns="arm",
                                   values="combined_normalized_rmse")
        differences["paired_ivr_minus_random"] = differences.current_ivr - differences.random
        by_state = differences.groupby(["seed", "source_budget"]).agg(["mean", "std"])
        seq._write_csv_once(args.output / "repeat_outcomes.csv", points)
        differences.to_csv(args.output / "paired_repeat_differences.csv")
        by_state.to_csv(args.output / "optimization_variability.csv")
        seq._write_json_once(args.output / "complete.json", {
            "new_main_like_repeat_fits": int(points.member.ne(0).sum()), "test_truth_access_count": 0,
            "data_sha256": sha256_file(args.output / "repeat_outcomes.csv"),
        })


if __name__ == "__main__":
    main()
