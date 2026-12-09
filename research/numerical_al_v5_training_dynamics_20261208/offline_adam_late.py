"""Measure finite Adam against the five historically executed N0 L525→L557 batches."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from . import gpu_screen as g
from . import offline_adam as a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-extract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a.check_inputs()
    torch.use_deterministic_algorithms(True)
    latest = pd.read_csv(a.ROOT / "research/scientific_active_learning_agent_20261207/results/n0_h2_l653_42030/per_round.csv")
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in g.SEEDS:
        root = args.output / f"seed_{seed}"
        if (root / "compute.json").is_file():
            continue
        started = time.perf_counter()
        context = a.seq.SequentialSeedContext(seed, a.seq._partition(seed), root / "context", a.PREREG)
        archive = args.archive_extract / "trajectories_a100/rounds" / f"gradient_ivr32-{seed}"
        before, after = (g.pilot.bound_round(archive / name, context, budget)
                         for name, budget in (("round_06", 525), ("round_07", 557)))
        records = latest.loc[latest.seed.eq(seed) & latest.method.eq("N0")]
        for item, budget in ((before, 525), (after, 557)):
            hashes = set(records.loc[records.budget.eq(budget), "checkpoint_sha256"])
            g.pilot.require(hashes == {item["record"]["fit"]["checkpoint_sha256"]},
                            "V3 archive is not the latest matched N0 state")
        path = archive / "round_06/selection_receipt.json"
        reveal_path = archive / "round_06/reveal_receipt.json"
        selection, reveal = (g.pilot.read(p) for p in (path, reveal_path))
        ids = selection["outgoing_ids"]
        labeled, pool = (before["arrays"][f"{role}_indices"] for role in ("labeled", "unlabeled"))
        spots = g.pilot.cuda_locations(ids, context.ids(pool))
        train = np.r_[labeled, pool[spots]]
        g.pilot.require(np.array_equal(train, after["arrays"]["labeled_indices"])
                        and selection["fit_receipt_sha256"] == a.sha256_file(before["path"])
                        and reveal["selection_receipt_sha256"] == a.sha256_file(path)
                        and reveal["selected_ids_ordered_hash"] == a.stable_hash(ids)
                        and reveal["label_access"]["acquisitions_frozen"]
                        and not reveal["test_truth_access_count"], "Archived reveal invalid")
        store, known = g.historical_labeled_truth(context, labeled)
        store.freeze_acquisitions(ids)
        prior_truth = store.reveal(ids, "after_acquisition_fit")
        truth = context.validation_truth
        base, cold = (item["arrays"]["validation_predictions"][:, a.Q50] for item in (before, after))
        validation = context.roles["validation"]
        scales = np.array([context.preprocessing["target_scales"][e] for e in ("V1", "V2")])
        rows = []
        predictions = []
        cpu = 0.0
        for freeze in (False, True):
            mode = "frozen_statistics" if freeze else "normal"
            common = (context, before["checkpoint"], before["record"]["fit"]["checkpoint_state_hash"])
            control, elapsed = a.run_steps(*common, labeled, known, validation, freeze)
            cpu += elapsed
            batch, elapsed = a.run_steps(*common, train, np.vstack((known, prior_truth)), validation, freeze)
            cpu += elapsed
            for step in a.STEPS:
                for method, estimate in (("adam", batch[step]), ("same_L", control[step]),
                                         ("adam_minus_same_L", base + batch[step] - control[step])):
                    rows.append({"seed": seed, "budget": 525, "method": method, "bn": mode, "steps": step,
                                 **a.score(base, cold, estimate, truth, scales)})
                    predictions.extend({"sample_id": item, "seed": seed, "method": method, "bn": mode,
                                        "steps": step, "V1_q50_ml": float(x[0]), "V2_q50_ml": float(x[1])}
                                       for item, x in zip(context.ids(validation), estimate))
        pd.DataFrame(rows).to_csv(root / "cases.csv", index=False)
        pd.DataFrame(predictions).to_csv(root / "predictions.csv.gz", index=False,
                                        compression={"method": "gzip", "mtime": 0})
        a.seq._write_json_once(root / "compute.json", {
            "seed": seed, "new_fits": 0, "finite_adam_runs": 4, "optimizer_steps": 80,
            "cpu_seconds": cpu, "wall_seconds": time.perf_counter() - started,
            "new_candidate_labels": 0, "test_labels": 0, "historical_reveal_sha256": a.sha256_file(reveal_path),
            "before_checkpoint_sha256": a.sha256_file(before["checkpoint"]),
            "after_checkpoint_sha256": a.sha256_file(after["checkpoint"]),
            "cases_sha256": a.sha256_file(root / "cases.csv"),
            "predictions_sha256": a.sha256_file(root / "predictions.csv.gz"),
        })
        print(f"L525 OFFLINE_ADAM_DONE seed={seed}", flush=True)


if __name__ == "__main__":
    main()
