"""Replay the K3 prefix of a sealed V5 L333 Hybrid K10 cell on historical Stage A."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file

from .ensemble import select_committee

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = ROOT / "studies/active_learning/qgeognn_v2_row_sequential_b32/splits"
STAGE_A = HERE.parent / "numerical_al_v2_20261127/receipts/a100_stage_a/full"
SEEDS = (157, 887, 2357, 6101, 12203)


def read(path):
    return json.loads(path.read_text())


def checked(root, entry, name):
    path = root / name
    if sha256_file(path) != entry["files"][name]:
        raise ValueError(f"Protected V5 file changed {path}")
    return path


def replay(root, archive, seed):
    new_path = root / "hybrid/rounds" / f"hybrid_k10-{seed}" / "round_00"
    old_path = archive / "windows" / f"hybrid-{seed}" / "round_00" / "round_receipt.json"
    if not (new_path / "selection_receipt.json").is_file():
        return {"seed": seed, "status": "PENDING_UNSEALED"}
    fit_path = new_path / "fit_receipt.json"
    selection_path = new_path / "selection_receipt.json"
    fit, selection, old = read(fit_path), read(selection_path), read(old_path)
    state = read(checked(new_path, selection, "acquisition_artifacts/committee_state.json"))
    if (
        fit["seed"] != seed or fit["active_labels"] != 333 or fit["method"] != "hybrid_k10"
        or fit["test_truth_access_count"] or selection["test_truth_access_count"] or old["test_truth_access_count"]
        or selection["fit_receipt_sha256"] != sha256_file(fit_path)
        or fit["fit"]["checkpoint_sha256"] != old["fit"]["checkpoint_sha256"]
        or selection["acquisition_contract"]["audit"]["committee_state_sha256"] != stable_hash(state)
        or [m["member"] for m in selection["auxiliary_fits"]] != list(range(1, 10))
    ):
        raise ValueError("V5/Stage A source anchor or committee membership does not bind")
    split = pd.read_csv(PROTOCOL / f"row_seed_{seed}.csv", dtype={"sample_id": str})
    if not np.array_equal(split.canonical_index, np.arange(len(split))):
        raise ValueError("Noncanonical formal split")
    pool = np.load(checked(new_path, fit, "unlabeled_indices.npy"), allow_pickle=False)
    labeled = np.load(checked(new_path, fit, "labeled_indices.npy"), allow_pickle=False)
    pool_ids, labeled_ids = split.iloc[pool].sample_id.tolist(), split.iloc[labeled].sample_id.tolist()
    if (
        ids_hash(pool_ids) != old["pool_ids_hash"] or ids_hash(labeled_ids) != old["labeled_ids_hash"]
        or state["ordered_U_sha256"] != stable_hash(pool_ids)
        or state["ordered_L_sha256"] != stable_hash(labeled_ids)
        or old["fit"]["input"]["ordered_U_t_hash"] != stable_hash(pool_ids)
        or old["fit"]["input"]["ordered_L_t_hash"] != stable_hash(labeled_ids)
    ):
        raise ValueError("Current candidate or L order differs from the source anchor")
    latent = np.load(checked(new_path, fit, "latent.npy"), allow_pickle=False)
    prediction = np.load(checked(new_path, selection, "acquisition_artifacts/member_predictions.npy"), allow_pickle=False)
    scales = old["fit"]["input"]["endpoint_scales"]
    if prediction.shape != (10, len(pool_ids), 6):
        raise ValueError("Expected a full ordered K10 bank to test the K3 prefix")
    result = select_committee("hybrid", prediction[:3], [scales["V1"], scales["V2"]],
                              latent=latent, labeled_count=len(labeled_ids))
    new_ids = [pool_ids[i] for i in result["selected_candidate_positions"]]
    old_ids = old["outgoing_ids"]
    if len(set(old_ids)) != 32 or not set(old_ids) <= set(pool_ids):
        raise ValueError("Historical selected IDs do not bind the common U")
    old_aux = old["auxiliary_fits"]
    new_aux = selection["auxiliary_fits"][:2]
    status = "MATCH_ORDERED" if new_ids == old_ids else "MISMATCH_ORDERED"
    return {
        "seed": seed, "status": status, "overlap": len(set(new_ids) & set(old_ids)),
        "old_B32": old_ids, "new_B32": new_ids,
        "old_B32_sha256": stable_hash(old_ids), "new_B32_sha256": stable_hash(new_ids),
        "old_stage_a_round_sha256": sha256_file(old_path), "new_selection_sha256": sha256_file(selection_path),
        "same_auxiliary_tensor_state": [n["checkpoint_state_hash"] == o["checkpoint_state_hash"]
                                        for n, o in zip(new_aux, old_aux, strict=True)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b2-root", type=Path, required=True,
                        help="Immutable mirror of the V5 run root containing hybrid/rounds")
    parser.add_argument("--stage-a", type=Path, default=STAGE_A)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [replay(args.b2_root, args.stage_a, seed) for seed in SEEDS]
    report = {
        "status": "REFIT_REQUIRED" if any(row["status"] == "MISMATCH_ORDERED" for row in rows)
                  else "COMPLETE_ORDERED_REPLAY" if all(row["status"] == "MATCH_ORDERED" for row in rows) else "PENDING",
        "source": str(args.b2_root), "paired_l333": rows, "new_fits": 0, "labels_read": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print({row["seed"]: (row["status"], row.get("overlap")) for row in rows})


if __name__ == "__main__":
    main()
