"""Compare historical and revised L525 order using only sealed index arrays and split IDs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPOSITORY = Path(__file__).resolve().parents[3]
OLD = Path("llm_numerical_overnight_20261205")
NEW = Path("llm_numerical_revision_stagewise_20261206")
SPLITS = REPOSITORY / "studies/active_learning/qgeognn_v2_row_sequential_b32/splits"
ANCHORS = REPOSITORY / "research" / OLD / "stagewise_anchor_evidence.json"
SEEDS = (157, 887, 2357, 6101, 12203)
L0 = 333
AT_HANDOFF = 525
BATCH = 32


def load_json(path):
    return json.loads(path.read_text())


def checked(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected digest: {path}")
    return path


def id_hash(ids):
    return sha256(json.dumps(ids, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_state(directory, receipt_path, split, seed, method):
    receipt = load_json(directory / receipt_path)
    if (receipt["seed"], receipt["method"], receipt["round"], receipt["active_labels"],
            receipt["test_truth_access_count"]) != (seed, method, 6, AT_HANDOFF, 0):
        raise ValueError(f"Unexpected L525 identity: {directory}")
    labeled, pool = (
        np.load(checked(directory / filename, receipt["files"][filename]), allow_pickle=False)
        for filename in ("labeled_indices.npy", "unlabeled_indices.npy")
    )
    outer = split.loc[split.role.isin(("l0", "u0")), "canonical_index"].to_numpy(int)
    initial = split.loc[split.role.eq("l0"), "canonical_index"].to_numpy(int)
    if (len(labeled) != AT_HANDOFF or not np.array_equal(labeled[:L0], initial)
            or not np.array_equal(np.sort(np.r_[labeled, pool]), outer)):
        raise ValueError(f"Invalid disjoint L/U or initial prefix: {directory}")
    for values, name in ((labeled, "labeled_ids_hash"), (pool, "pool_ids_hash")):
        if id_hash(split.iloc[values].sample_id.tolist()) != receipt[name]:
            raise ValueError(f"Ordered canonical IDs differ from {name}: {directory}")
    return labeled, pool, receipt


def prefix_size(left, right):
    differences = np.flatnonzero(left != right)
    return int(differences[0]) if differences.size else len(left)


def compare(root, seed, anchor):
    historical = root / OLD / "task_b/rounds" / f"historical_replay-{seed}/round_06"
    revised = root / NEW / "a/handoffs" / str(seed)
    if not (revised / "manifest.json").is_file():
        return {"seed": seed, "status": "REVISED_L525_MANIFEST_ABSENT"}
    split = pd.read_csv(checked(SPLITS / f"row_seed_{seed}.csv", anchor["split_file_sha256"]))
    old_l, old_u, old = load_state(historical, "fit_receipt.json", split, seed, "historical_replay")
    new_l, new_u, new = load_state(revised, "manifest.json", split, seed, "scientific_purellm")
    common_after_initial = len(np.intersect1d(old_l[L0:], new_l[L0:]))
    rows = []
    for before in range(L0, AT_HANDOFF, BATCH):
        after = before + BATCH
        left, right = old_l[before:after], new_l[before:after]
        rows.append({"from": before, "to": after, "common_rows_in_same_B32": len(np.intersect1d(left, right)),
                     "identical_slots_in_same_B32": int((left == right).sum()),
                     "common_acquired_rows_through_budget": len(np.intersect1d(old_l[L0:after], new_l[L0:after]))})
    return {
        "seed": seed, "status": "SEALED_AND_ORDER_VERIFIED",
        "historical_index_path": str(historical.relative_to(root)),
        "revised_index_path": str(revised.relative_to(root)),
        "historical_ordered_hashes": {"L": old["labeled_ids_hash"], "U": old["pool_ids_hash"]},
        "revised_ordered_hashes": {"L": new["labeled_ids_hash"], "U": new["pool_ids_hash"]},
        "historical_checkpoint_sha256": old["fit"]["checkpoint_sha256"],
        "revised_checkpoint_sha256": new["checkpoint_sha256"],
        "initial_rows_common_in_identical_order": L0,
        "full_L_size": AT_HANDOFF, "full_U_size": len(old_u),
        "full_L_intersection": len(np.intersect1d(old_l, new_l)),
        "full_U_intersection": len(np.intersect1d(old_u, new_u)),
        "acquired_rows_per_path": AT_HANDOFF - L0, "acquired_rows_common": common_after_initial,
        "acquired_rows_exclusive_per_path": AT_HANDOFF - L0 - common_after_initial,
        "identical_slots_in_acquired_order": int((old_l[L0:] == new_l[L0:]).sum()),
        "longest_identical_ordered_L_prefix": prefix_size(old_l, new_l),
        "longest_identical_ordered_U_prefix": prefix_size(old_u, new_u),
        "batches": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpfs", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    anchors = {anchor["seed"]: anchor for anchor in load_json(ANCHORS)["seeds"]}
    results = [compare(args.gpfs, seed, anchors[seed]) for seed in args.seeds]
    print(json.dumps({"label_values_read": 0, "states": results}, indent=2))


if __name__ == "__main__":
    main()
