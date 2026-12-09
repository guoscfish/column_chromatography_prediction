"""Test 2B→B forward-backward selection against the same Current-U IVR objective."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from studies.active_learning.numerical_al_v2_20261127 import posterior
from studies.active_learning.numerical_al_v4_method_improvement_20261202.ivr import select_gradient_ivr

from .batch_reoptimization_audit import (
    HERE,
    digest,
    frozen_l333_data,
    l333,
    l525,
    read_json,
    split_rows,
    stable_hash,
    verify,
)


def removal_losses(current, candidate, moment):
    # Candidate factors already condition on all actually labeled rows.
    observed = candidate[current]
    design = observed.reshape(-1, observed.shape[-1])
    factor = cho_factor(np.eye(len(design)) + design @ design.T, lower=True)
    # Q = A(I + A.T A)^-1 with row blocks for the current selected set.
    q = cho_solve(factor, design).reshape(observed.shape)
    # Removing an information block uses I - A_i C A_i.T.
    innovation = np.eye(2) - q @ observed.transpose(0, 2, 1)
    numerator = q @ moment @ q.transpose(0, 2, 1)
    if np.any(np.linalg.eigvalsh(innovation) <= 0):
        raise FloatingPointError("Nonpositive observation downdate innovation")
    return np.trace(np.linalg.solve(innovation, numerator), axis1=1, axis2=2)


def evaluate(state, ids, selected, config):
    bank, labeled, pool, binding, _, _ = state
    batch_size = config["batch_size"]
    expected_greedy = selected["greedy_canonical_indices"]
    start = perf_counter()
    forward = select_gradient_ivr(bank, labeled, pool, batch_size=2 * batch_size)
    if forward["selected_canonical_indices"][:batch_size] != expected_greedy:
        raise ValueError("The first B32 differs from the frozen greedy control")
    current = list(forward["selected_candidate_positions"])
    moments = [forward["audit"]["final_risk"]]
    candidates = posterior.gradient_posterior_factors(
        bank[len(labeled):], bank[:len(labeled)], prior_precision=1.0, observation_noise=np.eye(2),
    )
    moment = posterior._reference_moment(candidates, np.eye(2) / 2, np.full(len(pool), 1 / len(pool)))
    removed = []
    for _ in range(batch_size):
        losses = removal_losses(current, candidates, moment)
        drop = int(np.argmin(losses))
        selected_pos = current.pop(drop)
        moments.append(moments[-1] + float(losses[drop]))
        removed.append({
            "removed_candidate_position": selected_pos,
            "removed_id": str(ids[pool[selected_pos]]),
            "risk_increase": float(losses[drop]),
        })
    final = select_gradient_ivr(bank, labeled, pool, batch_size=batch_size,
                                selected_candidate_positions=current)
    risk = final["audit"]["final_risk"]
    if not np.isclose(risk, moments[-1], rtol=1e-9, atol=1e-10):
        raise FloatingPointError("Sum of backward risks disagrees with a direct batch solve")
    greedy = selected["greedy_risk"]
    extra = (greedy - risk) / (selected["initial_risk"] - greedy)
    selected_ids = ids[final["selected_canonical_indices"]].tolist()
    row = {
        "state": selected["state"], "seed": selected["seed"], "B_forward": 2 * batch_size,
        "B_final": batch_size, "greedy_final_risk": greedy, "forward_final_risk": moments[0],
        "forward_backward_final_risk": risk, "absolute_gain_vs_greedy": greedy - risk,
        "gain_relative_to_greedy_risk_reduction": extra,
        "b32_intersection": len(set(final["selected_canonical_indices"]) & set(expected_greedy)),
        "meets_one_percent_mechanism_threshold": extra >= config["swap"]["minimum_relative_gain_for_refit"],
        "risk_trace_direct_check_abs_error": abs(risk - moments[-1]),
        "cpu_seconds": perf_counter() - start,
    }
    receipt = {
        **row, **binding, "chosen_ids_ordered": selected_ids,
        "chosen_ids_ordered_hash": stable_hash(selected_ids),
        "forward_64_canonical_indices": forward["selected_canonical_indices"], "removed": removed,
        "new_label_reveals": 0,
    }
    return row, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-extract", type=Path, required=True)
    parser.add_argument("--greedy-receipts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    base_receipt = read_json(args.greedy_receipts.parent / "run_receipt.json")
    verify(args.greedy_receipts, base_receipt["output_sha256"][args.greedy_receipts.name])
    verify(HERE / "FROZEN_CONFIG.json", base_receipt["frozen_config_sha256"])
    config = read_json(HERE / "FROZEN_CONFIG.json")
    archive = {(item["seed"], item["state"]): item for item in read_json(args.greedy_receipts)}
    early = frozen_l333_data()
    rows, receipts = [], []
    for seed in config["pre_result_seeds"]:
        ids, roles = split_rows(seed)
        states = (
            ("common_L333", l333(early, seed, ids, roles)),
            ("N0_own_L525", l525(args.v3_extract, seed, ids, roles)),
        )
        for origin, state in states:
            row, receipt = evaluate(state, ids, archive[seed, origin], config)
            rows.append(row)
            receipts.append(receipt)
            print(origin, seed, row["gain_relative_to_greedy_risk_reduction"], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    summary, selections = args.output / "forward_backward.csv", args.output / "forward_backward_receipts.json"
    with summary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    selections.write_text(json.dumps(receipts, indent=2) + "\n")
    receipt = {
        "states_analyzed": len(rows), "cpu_wall_seconds": perf_counter() - start,
        "new_fits": 0, "new_label_reveals": 0, "new_api_calls": 0,
        "source_greedy_receipts_sha256": digest(args.greedy_receipts),
        "output_sha256": {path.name: digest(path) for path in (summary, selections)},
    }
    (args.output / "forward_backward_run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
