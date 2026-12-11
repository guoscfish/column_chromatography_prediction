"""Report only aggregate condition contrasts on known development roles."""

import argparse
import csv
import sys
from pathlib import Path

from research.llm_numerical_overnight_20261205 import summarize_task_d as archive

from .collect_short_window import load_json


AXES = {"EA_fraction", "V/ul", "Volume of loading solvent/ul"}


def response_rows(root, original_a1, admission):
    data = archive.features()
    verified = {entry["seed"]: entry["a1_fit_nodes"] for entry in load_json(admission)["states"]
                if entry["origin"] == "S" and entry["a1_prefix_status"] == "VERIFIED"}
    for path in sorted(root.glob("seed_*_complete.json")):
        complete = load_json(path)
        seed = complete["contract"]["seed"]
        split = archive.formal_partition(seed)
        ids = split.loc[split.role.eq("validation"), "sample_id"].tolist()
        truth = archive.RestrictedLabelStore(archive.SOURCE_DATA, split).reveal(ids, "initial_fit")
        for index, num in enumerate(complete["curve"], start=3):
            for strategy, branch in (("S", original_a1 / "pure" / "rounds" / f"B-{seed}"),
                                     ("N", root / "rounds" / f"N-{seed}")):
                node = branch / f"round_{index:02d}"
                receipt = node / "fit_receipt.json"
                fit = load_json(receipt)
                sealed = num if strategy == "N" else verified[seed][str(num["budget"])]
                if (fit["test_truth_access_count"] != 0 or fit["seed"] != seed
                        or fit["active_labels"] != num["budget"]
                        or archive.sha256_file(receipt) != sealed["fit_receipt_sha256"]):
                    raise ValueError("short window receipt drift")
                valid = archive.checked_array(node, fit, "validation_indices")
                if data.iloc[valid].sample_id.tolist() != ids:
                    raise ValueError("development support differs from the original order")
                predictions = archive.checked_array(node, fit, "validation_predictions")
                for row in archive.validation_response(data, valid, truth, predictions[:, [1, 4]]):
                    if row["axis"] in AXES:
                        yield {"seed": seed, "strategy": strategy, "budget": num["budget"], **row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counterfactual", type=Path, required=True)
    parser.add_argument("--original-a1", type=Path, required=True)
    parser.add_argument("--admission", type=Path, required=True)
    args = parser.parse_args()
    rows = list(response_rows(args.counterfactual, args.original_a1, args.admission))
    if rows:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
