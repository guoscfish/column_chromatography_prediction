"""Independently link V4 sealed Fixed-U0 windows and reproduce archival risk summaries."""

from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "numerical_al_v3_long_horizon_20261129"
V4 = HERE.parent / "numerical_al_v4_method_improvement_20261202"
SEEDS = (157, 887, 2357, 6101, 12203)
METRIC = "combined_normalized_rmse"
PHASES = (("A", "common", 0, 6), ("B", "gradient_ivr32", 15, 18))


def require(value, message):
    if not value:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text())


def read_indices(directory, fit, name, archived_indices):
    relative = f"{name}_indices.npy"
    path = directory / relative
    raw = path.read_bytes() if path.is_file() else archived_indices[path.parts[-5:]]
    require(sha256(raw).hexdigest() == fit["files"][relative], f"Canonical support hash differs: {path}")
    return np.load(io.BytesIO(raw), allow_pickle=False)


def trajectory(root, origin, method, seed, rounds, ids, terminal, archived_indices):
    key = f"{origin}-{method}-{seed}"
    source = read(root / "rounds" / key / "source.json")
    expected_labeled, expected_pool = None, None
    rows = []
    for index in rounds:
        directory = root / "rounds" / key / f"round_{index:02d}"
        fit_path = directory / "fit_receipt.json"
        fit = read(fit_path)
        labeled, pool = (read_indices(directory, fit, name, archived_indices) for name in ("labeled", "unlabeled"))
        require((fit["seed"], fit["method"], fit["round"], fit["active_labels"], fit["test_truth_access_count"])
                == (seed, method, index, 333 + 32 * index, 0), f"Invalid fit identity at {directory}")
        require(len(labeled) == fit["active_labels"] and len(np.unique(np.r_[labeled, pool])) == 3330
                and fit["labeled_ids_hash"] == stable_hash(ids[labeled].tolist())
                and fit["pool_ids_hash"] == stable_hash(ids[pool].tolist()),
                f"Invalid canonical L/U support at {directory}")
        if expected_labeled is not None:
            require(np.array_equal(labeled, expected_labeled) and np.array_equal(pool, expected_pool),
                    f"Non-contiguous ordered trajectory at {directory}")
        else:
            require(fit["fit"]["checkpoint_sha256"] == source["checkpoint_sha256"],
                    f"Origin checkpoint changed at {directory}")
        picks = []
        if index == rounds.stop - 1:
            require(terminal[key] == sha256_file(fit_path), f"Final result is not bound to the sealed phase at {directory}")
        else:
            selection_path = directory / "selection_receipt.json"
            selection, reveal = read(selection_path), read(directory / "reveal_receipt.json")
            picks = selection["outgoing_ids"]
            access = reveal["label_access"]
            require(len(set(picks)) == len(picks) == 32 and set(picks) <= set(ids[pool])
                    and selection["fit_receipt_sha256"] == sha256_file(fit_path)
                    and reveal["selection_receipt_sha256"] == sha256_file(selection_path)
                    and reveal["selected_ids_ordered_hash"] == stable_hash(picks)
                    and access["requested_ids_hash"] == ids_hash(picks) and access["requested_rows"] == 32
                    and access["acquisitions_frozen"] and access["roles"] == "u0"
                    and selection["test_truth_access_count"] == reveal["test_truth_access_count"] == 0,
                    f"Illegal, unsealed or mismapped acquisition at {directory}")
            require(selection["acquisition_contract"]["audit"]["reference"]
                    == ("current_u" if method == "current_ivr" else "fixed_u0"),
                    f"Reference objective differs from assigned arm at {directory}")
            location = dict(zip(ids[pool], pool, strict=True))
            moved = np.asarray([location[row] for row in picks])
            expected_labeled, expected_pool = np.r_[labeled, moved], pool[~np.isin(pool, moved)]
        rows.append({"budget": fit["active_labels"], "nrmse": fit["validation"][METRIC],
                     "checkpoint": fit["fit"]["checkpoint_sha256"], "chosen": picks})
    return rows


def aulc(values, budgets):
    return float(np.trapezoid(values, x=budgets) / (budgets[-1] - budgets[0]))


def audit(output):
    ids = pd.read_csv(SOURCE_DATA, usecols=["sample_id"]).sample_id.astype(str).to_numpy()
    archive_path = V4 / "results/sample_predictions_and_indices.tar.gz"
    indexed_members = {}
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            path = Path(member.name)
            if member.isfile() and path.name in ("labeled_indices.npy", "unlabeled_indices.npy"):
                indexed_members[path.parts[-5:]] = archive.extractfile(member).read()
    points, pairs = [], []
    roots = []
    for phase, origin, first, last in PHASES:
        root = V4 / "receipts/completed_v4" / f"phase_{phase}"
        complete = read(root / "complete.json")
        require(complete["contract_sha256"] == sha256_file(root / "contract.json"),
                f"V4 terminal phase contract changed at {root}")
        roots.append({"phase": phase, "completion_sha256": sha256_file(root / "complete.json")})
        for seed in SEEDS:
            rounds = range(first, last + 1)
            args = root, origin
            opts = seed, rounds, ids, complete["terminal_fit_receipts"], indexed_members
            current = trajectory(*args, "current_ivr", *opts)
            fixed = trajectory(*args, "fixed_ivr", *opts)
            all_same = True
            first_divergence = None
            for a, b in zip(current, fixed, strict=True):
                equal_checkpoint = a["checkpoint"] == b["checkpoint"]
                equal_order = a["chosen"] == b["chosen"] if a["chosen"] else None
                points.append({"phase": phase, "seed": seed, "budget": a["budget"],
                               "nrmse_current": a["nrmse"], "nrmse_fixed": b["nrmse"],
                               "same_model_bytes": equal_checkpoint, "same_ordered_B32": equal_order,
                               "batch_overlap": len(set(a["chosen"]) & set(b["chosen"])) if a["chosen"] else None,
                               "unbroken_identical_prefix": all_same and equal_checkpoint})
                if all_same and equal_order is False:
                    first_divergence = a["budget"]
                all_same = all_same and equal_checkpoint and (equal_order is not False)
            budgets = [a["budget"] for a in current]
            baseline = aulc([a["nrmse"] for a in current], budgets)
            candidate = aulc([b["nrmse"] for b in fixed], budgets)
            pairs.append({"phase": phase, "seed": seed, "start": budgets[0], "end": budgets[-1],
                          "paired_aulc_delta": candidate - baseline, "current_aulc": baseline, "fixed_aulc": candidate,
                          "paired_endpoint_delta": fixed[-1]["nrmse"] - current[-1]["nrmse"],
                          "first_ordered_selection_divergence": first_divergence})
    verified_v3_path = V3 / "reports/sealed_L1485/per_round.csv"
    frame = pd.read_csv(verified_v3_path)
    frame = frame.loc[frame.method.eq("gradient_ivr32")].sort_values(["seed", "active_labels"])
    long_rows = []
    expected = np.arange(333, 1486, 32)
    for seed, rows in frame.groupby("seed"):
        require(np.array_equal(rows.active_labels, expected) and rows.checkpoint_sha256.str.len().eq(64).all(),
                f"Unsealed Current-U historical cohort for seed {seed}")
        for low, high in ((333, 525), (525, 813), (813, 1005), (333, 1005), (1229, 1325), (1229, 1485), (333, 1485)):
            window = rows.loc[rows.active_labels.between(low, high)]
            long_rows.append({"seed": seed, "start": low, "end": high, "historical_current_aulc": aulc(window[METRIC], window.active_labels.to_numpy()),
                              "historical_current_terminal_nrmse": window[METRIC].iloc[-1]})
    replay_path = V4 / "diagnostics/ivr_mechanism/states.csv"
    replay = pd.read_csv(replay_path)
    require(len(replay) == 20 and set(replay.seed) == set(SEEDS), "Incomplete archived V3 state replay")
    fixed_reference = replay.query("budget == 1229")
    fl_path = V4 / "diagnostics/facility_equivalence.json"
    fl = read(fl_path)["results"]
    require(len(fl) == 50 and all(row["ordered_B32_identical"] and row["all_scaled_singleton_scores_exact"] for row in fl),
            "Archived production FL equivalence no longer binds 50 verified replay rows")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(points).to_csv(output / "v4_paired_rounds.csv", index=False)
    pd.DataFrame(pairs).to_csv(output / "v4_paired_seed_summary.csv", index=False)
    pd.DataFrame(long_rows).to_csv(output / "v3_historical_current_ivr.csv", index=False)
    fixed_reference.to_csv(output / "v4_archived_l1229_replay.csv", index=False)
    receipt = {
        "V4_phase_receipts": roots, "V4_recomputed_points": len(points), "V4_recomputed_paired_seeds": len(pairs),
        "V4_ordered_indices_archive_sha256": sha256_file(archive_path),
        "V3_historical_current_budget_points": len(frame), "V3_historical_metric_sha256": sha256_file(verified_v3_path),
        "V4_L1229_diagnostic_source_sha256": sha256_file(replay_path),
        "V4_FL_equivalence_source_sha256": sha256_file(fl_path), "V4_FL_replay_states": len(fl),
        "new_fits": 0, "training_or_test_label_reads": 0,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    audit(ap.parse_args().output)
