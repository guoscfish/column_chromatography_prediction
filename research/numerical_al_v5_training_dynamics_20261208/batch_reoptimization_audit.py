"""Audit a single full-candidate IVR swap sweep on archived Row-level states."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import scipy

from research.model_misspecification_scientific_al_20261207.scripts.common_state_proxy import (
    frozen_l333_bank,
    frozen_l333_data,
)
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr

from .selectors import reoptimize_batch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPLITS = ROOT / "studies/active_learning/qgeognn_v2_row_sequential_b32/splits"


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(path, expected):
    result = digest(path)
    if result != expected:
        raise ValueError(f"Incorrect archive bytes: {path}")
    return result


def split_rows(seed):
    with (SPLITS / f"row_seed_{seed}.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    if [int(row["canonical_index"]) for row in rows] != list(range(len(rows))):
        raise ValueError("Expected canonical split order")
    return np.array([row["sample_id"] for row in rows]), np.array([row["role"] for row in rows])


def validate_coordinates(labeled, pool, ids, roles, config_size, receipt):
    if (
        len(labeled) != config_size
        or not np.array_equal(np.sort(np.r_[labeled, pool]), np.flatnonzero(np.isin(roles, ["l0", "u0"])))
        or not set(np.flatnonzero(roles == "l0")).issubset(labeled)
        or stable_hash(ids[labeled].tolist()) != receipt["labeled_hash"]
        or stable_hash(ids[pool].tolist()) != receipt["pool_hash"]
    ):
        raise ValueError("Canonical L/U binding mismatch")


def l525(root, seed, ids, roles):
    state = root / f"trajectories_a100/rounds/gradient_ivr32-{seed}/round_06"
    fit_path = state / "fit_receipt.json"
    fit, sel = read_json(fit_path), read_json(state / "selection_receipt.json")
    contract = sel["acquisition_contract"]
    checkpoint = verify(state / "model/best.pt", fit["fit"]["checkpoint_sha256"])
    if (
        fit["seed"] != seed
        or fit["round"] != 6
        or fit["method"] != "gradient_ivr32"
        or (contract["outer_seed"], contract["source_round"]) != (seed, 6)
        or (fit["test_truth_access_count"], sel["test_truth_access_count"]) != (0, 0)
        or contract["source_checkpoint_sha256"] != checkpoint
        or contract["source_checkpoint_state_hash"] != fit["fit"]["checkpoint_state_hash"]
    ):
        raise ValueError("V3 source checkpoint binding mismatch")
    verify(fit_path, sel["fit_receipt_sha256"])
    contract_path = state / "acquisition_artifacts/contract.json"
    verify(contract_path, sel["files"]["acquisition_artifacts/contract.json"])
    if read_json(contract_path) != contract:
        raise ValueError("Acquisition contract mismatch")
    labeled_path, pool_path = (state / name for name in ("labeled_indices.npy", "unlabeled_indices.npy"))
    for path in (labeled_path, pool_path):
        verify(path, fit["files"][path.name])
    labeled, pool = (np.load(path, allow_pickle=False) for path in (labeled_path, pool_path))
    binding = {
        "fit_receipt_hash": sel["fit_receipt_sha256"],
        "selection_receipt_hash": digest(state / "selection_receipt.json"),
        "labeled_hash": contract["ordered_labeled_ids_hash"],
        "pool_hash": contract["ordered_pool_ids_hash"],
        "checkpoint_sha256": checkpoint,
        "checkpoint_state_hash": contract["source_checkpoint_state_hash"],
        "bank_sha256": verify(
            state / "acquisition_artifacts/gradient_bank.npy",
            sel["files"]["acquisition_artifacts/gradient_bank.npy"],
        ),
    }
    validate_coordinates(labeled, pool, ids, roles, 525, binding)
    if stable_hash(sel["outgoing_ids"]) != contract["selected_ids_ordered_hash"]:
        raise ValueError("Archived B32 ID mismatch")
    bank = np.load(state / "acquisition_artifacts/gradient_bank.npy", allow_pickle=False)
    return bank, labeled, pool, binding, sel["outgoing_ids"], contract["audit"]["final_risk"]


def l333(orders, seed, ids, roles):
    bank, receipt = frozen_l333_bank(seed)
    labeled, pool = orders[seed]
    binding = {
        "fit_receipt_hash": receipt["frozen_fit_receipt_sha256"],
        "labeled_hash": receipt["ordered_labeled_ids_sha256"],
        "pool_hash": receipt["ordered_pool_ids_sha256"],
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "checkpoint_state_hash": receipt["checkpoint_state_hash"],
        "bank_sha256": receipt["bank_sha256"],
        "historical_cuda_bank_sha256": receipt["historical_bank_sha256"],
        "archived_cpu_greedy_vs_cuda_greedy_set_overlap": receipt["cpu_regreedy_frozen_b32_set_overlap"],
    }
    if receipt["seed"] != seed or receipt["origin"] != "cpu_regenerated_frozen_checkpoint":
        raise ValueError("Unexpected L333 bank provenance")
    validate_coordinates(labeled, pool, ids, roles, 333, binding)
    return bank, labeled, pool, binding, None, receipt["cpu_regreedy_final_risk"]


def evaluate(state, ids, seed, origin, config):
    bank, labeled, pool, binding, archive_batch, archive_risk = state
    if bank.shape != (3330, 2, 512):
        raise ValueError("Wrong Jacobian dimensions")
    greedy = select_gradient_ivr(bank, labeled, pool, batch_size=config["batch_size"])
    greedy_ids = ids[greedy["selected_canonical_indices"]].tolist()
    if archive_batch is not None and archive_batch != greedy_ids:
        raise ValueError(f"V3 chronological greedy replay failed for seed {seed}")
    risk0 = greedy["audit"]["initial_risk"]
    risk1 = greedy["audit"]["final_risk"]
    if not np.isclose(risk1, archive_risk, rtol=1e-7, atol=1e-10):
        raise ValueError(f"Historical risk replay failed for seed {seed} at {origin}")
    variant = reoptimize_batch(
        bank, labeled, pool, greedy, passes=config["swap"]["passes"],
        tolerance=config["swap"]["absolute_risk_tolerance"],
    )
    risk2 = variant["audit"]["final_risk"]
    variant_ids = ids[variant["selected_canonical_indices"]].tolist()
    if len(set(variant_ids)) != config["batch_size"]:
        raise ValueError("Duplicate candidates in swap batch")
    improvement = (risk1 - risk2) / (risk0 - risk1)
    summary = {
        "state": origin, "seed": seed, "labeled": len(labeled), "candidates": len(pool),
        "initial_risk": risk0, "greedy_risk": risk1, "swap_risk": risk2,
        "absolute_gain": risk1 - risk2, "gain_relative_to_greedy_risk_reduction": improvement,
        "gain_relative_to_greedy_final_risk": (risk1 - risk2) / risk1,
        "passes": config["swap"]["passes"], "swaps": len(variant["audit"]["swaps"]),
        "b32_intersection": len(set(greedy_ids) & set(variant_ids)),
        "meets_one_percent_mechanism_threshold": improvement >= config["swap"]["minimum_relative_gain_for_refit"],
        "archive_greedy_risk": archive_risk, "risk_replay_abs_error": abs(risk1 - archive_risk),
        "matches_archived_cuda_greedy_order": None if archive_batch is None else greedy_ids == archive_batch,
        "greedy_cpu_seconds": greedy["audit"]["elapsed_seconds"],
        "swap_cpu_seconds": variant["audit"]["elapsed_seconds"],
        "greedy_direct_check_max_error": greedy["audit"]["direct_covariance_max_error"],
        "swap_direct_check_max_error": variant["audit"]["direct_covariance_max_error"],
    }
    receipt = {
        **summary, **binding, "greedy_ordered_ids_hash": stable_hash(greedy_ids),
        "swap_ordered_ids_hash": stable_hash(variant_ids),
        "greedy_ordered_ids": greedy_ids, "swap_ordered_ids": variant_ids,
        "greedy_canonical_indices": greedy["selected_canonical_indices"],
        "swap_canonical_indices": variant["selected_canonical_indices"],
        "move_trace": variant["audit"]["swaps"],
        "candidate_labels_read": 0, "development_labels_read": 0, "sealed_test_labels_read": 0,
        "new_label_reveal": False,
    }
    return summary, receipt


def make_figure(rows, path, config):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    threshold = 100 * config["swap"]["minimum_relative_gain_for_refit"]
    for ax, origin, title in zip(
        axes, config["frozen_origins"], ("Common L333 · CPU-rebuilt bank", "IVR own L525 · archived CUDA bank"),
        strict=True,
    ):
        group = [row for row in rows if row["state"] == origin]
        ax.bar([str(row["seed"]) for row in group],
               [100 * row["gain_relative_to_greedy_risk_reduction"] for row in group], color="#2b6e8c")
        ax.axhline(threshold, color="#b33424", linestyle="--", linewidth=1, label="Frozen 1% screen")
        ax.set_title(title)
        ax.set_xlabel("Seed")
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper right", frameon=False, fontsize=8)
    axes[0].set_ylabel("Additional IVR gain (% of greedy reduction)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-extract", type=Path, required=True, help="Verified V3 bundle's extracted root")
    parser.add_argument("--v3-archive", type=Path, required=True, help="V3 archive with .sha256 sidecar")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    config_path = HERE / "FROZEN_CONFIG.json"
    config = read_json(config_path)
    archive_sha = verify(args.v3_archive, Path(f"{args.v3_archive}.sha256").read_text().split()[0])
    args.output.mkdir(parents=True, exist_ok=True)
    early = frozen_l333_data()
    rows, receipts = [], []
    for seed in config["pre_result_seeds"]:
        ids, roles = split_rows(seed)
        states = (
            ("common_L333", l333(early, seed, ids, roles)),
            ("N0_own_L525", l525(args.v3_extract, seed, ids, roles)),
        )
        for origin, state in states:
            row, receipt = evaluate(state, ids, seed, origin, config)
            rows.append(row)
            receipts.append(receipt)
            print(origin, seed, row["swaps"], row["gain_relative_to_greedy_risk_reduction"], flush=True)
    with (args.output / "per_state.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "candidate_receipts.json").write_text(json.dumps(receipts, indent=2) + "\n")
    make_figure(rows, args.output / "batch_reoptimization.png", config)
    metadata = {
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "machine": platform.machine(), "platform": platform.platform(),
        "v3_archive_sha256": archive_sha, "frozen_config_sha256": digest(config_path),
        "states_analyzed": len(rows), "wall_seconds": perf_counter() - start,
        "new_full_fits": 0, "auxiliary_fits": 0, "new_gpu_gradient_banks": 0,
        "api_calls": 0, "label_reveals": 0, "development_label_reads": 0, "test_label_reads": 0,
        "output_sha256": {
            name: digest(args.output / name)
            for name in ("per_state.csv", "candidate_receipts.json", "batch_reoptimization.png")
        },
    }
    (args.output / "run_receipt.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
