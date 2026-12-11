"""Compare three strict development condition axes at sealed Numerical-origin nodes."""

import argparse
import csv
from pathlib import Path
import sys

from research.llm_numerical_overnight_20261205 import summarize_task_d as archive

from .collect_numeric_origin import archived_ivr_curves, file_sha, live_curve, load_json
from .preflight import BUDGETS, REPO, SEEDS, STUDY, V4, rows
from .short_window_response import AXES


def condition_rows(root, admission):
    files = {seed: root / f"seed_{seed}_complete.json" for seed in SEEDS}
    sealed = {seed: path for seed, path in files.items() if path.is_file()}
    if not sealed:
        return
    report = load_json(admission)
    report_sha = file_sha(admission)
    entries = {entry["seed"]: entry for entry in report["states"]
               if entry["origin"] == "N" and entry["seed"] in sealed}
    _, _, native = archived_ivr_curves(entries, REPO)
    existing = {(int(r["seed"]), int(r["budget"]), r["axis"], r["endpoint"]): r
                for r in rows(REPO, V4 / "results/validation_local_response.csv")
                if r["phase"] == "A" and r["origin"] == "common" and r["method"] == "current_ivr"
                and int(r["budget"]) in BUDGETS and r["axis"] in AXES}
    data = archive.features()
    for seed, path in sealed.items():
        anchor = entries[seed]["task_d_fit_nodes"][str(BUDGETS[0])]
        _, _, curve, _ = live_curve(path, seed, report, report_sha, anchor)
        split = archive.formal_partition(seed)
        ids = split.loc[split.role.eq("validation"), "sample_id"].tolist()
        if len(ids) != 416:
            raise ValueError("Numerical-origin comparison requires the frozen 416 development rows")
        truth = archive.RestrictedLabelStore(archive.SOURCE_DATA, split).reveal(ids, "initial_fit")
        for archived, node in zip(native[seed], curve, strict=True):
            budget = node["budget"]
            folder = root / "rounds" / f"S-{seed}" / f"round_{(budget - 333) // 32:02d}"
            receipt = folder / "fit_receipt.json"
            fit = load_json(receipt)
            if (file_sha(receipt) != node["fit_receipt_sha256"] or fit["seed"] != seed
                    or fit["active_labels"] != budget or fit["test_truth_access_count"] != 0
                    or fit["fit"]["checkpoint_sha256"] != node["checkpoint_sha256"]):
                raise ValueError(f"seed {seed} L{budget} scientific fit receipt changed")
            valid = archive.checked_array(folder, fit, "validation_indices")
            if data.iloc[valid].sample_id.tolist() != ids:
                raise ValueError(f"seed {seed} L{budget} development support changed")
            prediction = archive.checked_array(folder, fit, "validation_predictions")
            for row in archive.validation_response(data, valid, truth, prediction[:, [1, 4]]):
                if row["axis"] not in AXES:
                    continue
                comparison = existing[seed, budget, row["axis"], row["endpoint"]]
                if int(comparison["strict_level_pairs"]) != row["strict_level_pairs"]:
                    raise ValueError("Historical and new strict development supports differ")
                s, n = row["difference_mae_ml"], comparison["difference_mae_ml"]
                yield {
                    "seed": seed, "budget": budget, "axis": row["axis"], "endpoint": row["endpoint"],
                    "strict_level_pairs": row["strict_level_pairs"], "s_difference_mae_ml": s,
                    "n_difference_mae_ml": n, "delta_n_minus_s": float(n) - s if n and s is not None else None,
                    "scientific_fit_receipt_sha256": node["fit_receipt_sha256"],
                    "ivr_fit_receipt_sha256": archived["fit_receipt_sha256"],
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counterfactual", type=Path, required=True)
    parser.add_argument("--admission", type=Path, default=STUDY / "gpfs_admission_20261211.json")
    args = parser.parse_args()
    records = list(condition_rows(args.counterfactual, args.admission))
    if records:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
