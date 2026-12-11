"""Verify scientific trajectory progress from mirrored GPFS receipt metadata."""
import csv
from hashlib import sha256
import json
import re
import tarfile

from menu_inputs import HERE, R, S, SEEDS, check, reveal_check, rows, same, stable

ARCHIVE = HERE / "status_archive/scientific_receipts.tar.gz"
RECEIPT_PATH = R / "scientific_active_learning_agent_20261207/results/42030_paid_trajectories_verified.json"
TRACK = re.compile(r"trajectories/(A1-adaptive-scientific-v1|P1|H1|H2|N0)-(\d+)/round_(\d\d)/fit_receipt\.json")


def item(tar, path):
    with tar.extractfile(path) as fp:
        raw = fp.read()
    return json.loads(raw), sha256(raw).hexdigest()


def verify():
    summary = json.loads(RECEIPT_PATH.read_text())
    development = {seed: stable(sorted(row["sample_id"] for row in rows(
                    S / f"qgeognn_v2_row_sequential_b32/splits/row_seed_{seed}.csv")
                    if row["role"] == "validation")) for seed in SEEDS}
    records = []
    with tarfile.open(ARCHIVE) as tar:
        for name in tar.getnames():
            match = TRACK.fullmatch(name)
            if match is None:
                continue
            track, seed, step = match.groups()
            track = "A1" if track.startswith("A1") else track
            seed, step = int(seed), int(step)
            fit, seal = item(tar, name)
            if not step:
                continue
            source_dir = str(fit["round"] - 1).zfill(2)
            previous = name.replace(f"/round_{step:02}/", f"/round_{source_dir}/")
            source, source_hash = item(tar, previous)
            selected_path = previous.replace("fit_receipt.json", "selection_receipt.json")
            revealed_path = previous.replace("fit_receipt.json", "reveal_receipt.json")
            selected, selected_hash = item(tar, selected_path)
            revealed, _ = item(tar, revealed_path)
            batch = selected["outgoing_ids"]
            check(fit["seed"] == source["seed"] == seed and fit["round"] == step
                  and fit["active_labels"] == 333 + 32 * step and not fit["reused_stage_a"]
                  and fit["test_truth_access_count"] == fit["fit"]["test_labels_used_for_fit_or_checkpoint_selection"] == 0
                  and fit["fit"]["initialization_hash"] == source["fit"]["initialization_hash"]
                  and fit["fit"]["validation_ids_hash"] == development[seed]
                  and source["fit"].get("validation_ids_hash", development[seed]) == development[seed]
                  and fit["fit"]["validation_rows"] == 416
                  and same(fit["validation"]["combined_normalized_rmse"],
                           fit["fit"]["best_validation_combined_normalized_rmse"])
                  and selected["fit_receipt_sha256"] == source_hash
                  and revealed["selection_receipt_sha256"] == selected_hash
                  and revealed["selected_ids_ordered_hash"] == stable(batch)
                  and len(batch) == len(set(batch)) == 32, name)
            reveal_check(revealed["label_access"], batch)
            records.append({"track": track, "seed": seed, "round": step, "budget": fit["active_labels"],
                            "fit_receipt_sha256": seal, "checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
                            "selection_sha256": selected_hash, "nrmse": fit["validation"]["combined_normalized_rmse"]})
    groups = {}
    for record in sorted(records, key=lambda r: (r["track"], r["seed"], r["round"])):
        key = record["track"], record["seed"]
        steps = groups.setdefault(key, [])
        check(record["round"] == len(steps) + 1, key)
        steps.append(record)
    for label, count in summary["completed_by_seed"].items():
        track, seed = label.split("-")
        check(len(groups.get((track, int(seed)), [])) == count, label)
    path = HERE / "scientific_progress.csv"
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, records[0])
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda r: (r["track"], r["seed"], r["round"])))
    print({track: sum(len(group) for (method, _), group in groups.items() if method == track)
           for track in ("P1", "H1", "H2", "A1", "N0")})


if __name__ == "__main__":
    verify()
