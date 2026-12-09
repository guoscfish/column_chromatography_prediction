"""Gate and resume Phase 2/3 using the sealed Phase 1 GPU decisions and cold fits."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from research.scientific_active_learning_agent_20261207.track_a_numerical import pilot
from research.scientific_active_learning_agent_20261207.track_b_purellm.runner import _parity_ok
from src.qgeognn_al.active_learning_v2 import sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from studies.active_learning.numerical_al_v2_20261127.states import PREREG, check_inputs, load_model

from . import gpu_screen as g
from .selectors import trajectory_ivr

HERE = Path(__file__).resolve().parent
GATE = HERE / "CONTINUATION_GATE.json"
METRIC = "combined_normalized_rmse"
SEEDS, METHODS = g.SEEDS, g.METHODS


def phase1_gate(args):
    gate = pilot.read(GATE)
    cases = [(seed, budget) for seed in SEEDS for budget in (333, 525)]
    missing = [f"{seed}/L{budget}" for seed, budget in cases
               if not (args.phase1 / f"seed_{seed}/L{budget}/complete.json").exists()]
    if missing:
        return {"promoted": [], "missing_phase1_cases": missing}
    output, rows, similar = {}, [], 0
    for seed, budget in cases:
        root = args.phase1 / f"seed_{seed}/L{budget}"
        menu_path = root / "sealed_menu.json"
        menu = pilot.read(menu_path)
        complete = pilot.read(root / "complete.json")
        pilot.require(complete["sealed_menu_sha256"] == sha256_file(menu_path), "Phase 1 menu changed")
        a0 = pilot.read(root / "replay_best_512/result.json")
        options = menu["selected"]
        reference = set(options["replay_best_512"]["ids"])
        if seed != SEEDS[0]:
            similar += len(set(options[METHODS[0]]["ids"]) & set(options[METHODS[1]]["ids"])) >= gate["redundant_methods_overlap_rows"]
        for method in METHODS:
            candidate = pilot.read(root / method / "result.json")
            rows.append({"seed": seed, "budget": budget, "method": method,
                         "distinct_rows": len(set(options[method]["ids"]) - reference),
                         "candidate_minus_same_device_a0": candidate["candidate"][METRIC] - a0["candidate"][METRIC],
                         "candidate_minus_archived_n0": candidate["candidate"][METRIC] - candidate["current_U"][METRIC]})
    for method in METHODS:
        replica = [row for row in rows if row["method"] == method and row["seed"] != SEEDS[0]]
        results = np.array([r["candidate_minus_same_device_a0"] for r in replica])
        output[method] = {"distinct_cells": sum(row["distinct_rows"] >= 4 for row in replica),
                          "mean": float(results.mean()), "improved_cells": int(np.sum(results < 0))}
    distinct = [m for m in METHODS if output[m]["distinct_cells"] >=
                gate["minimum_cells_with_four_or_more_replacements_against_same_device_a0"]]
    eligible = [m for m in distinct if output[m]["mean"] <= gate["primary_phase1_gate_maximum_average_nrmse_regression"]
                and output[m]["improved_cells"] >= gate["primary_phase1_gate_minimum_improved_cells"]]
    reason = "independent Phase 1 gate"
    if not eligible:
        exception = gate["prespecified_short_window_mechanism_exception"]
        eligible = [m for m in distinct if output[m]["mean"] <= exception["maximum_average_nrmse_regression"]
                    and output[m]["improved_cells"] >= exception["minimum_improved_cells"]]
        eligible = sorted(eligible, key=lambda m: output[m]["mean"])[:exception["max_arms"]]
        reason = "prespecified one-arm mechanism exception" if eligible else "no qualifying arm"
    if similar >= gate["redundant_methods_overlap_cells_of_8"]:
        eligible = sorted(eligible, key=lambda m: output[m]["mean"])[:1]
    pd.DataFrame(rows).to_csv(args.output / "phase1_pairs.csv", index=False)
    return {"promoted": eligible, "reason": reason, "independent_screen": output,
            "similarity_cells": int(similar), "gate_sha256": sha256_file(GATE)}


def bind_source(source, context, labeled):
    fit = pilot.read(source / "fit_audit.json")
    pilot.require(fit["train_ids_hash"] == ids_hash(context.ids(labeled))
                  and fit["checkpoint_sha256"] == sha256_file(source / "best.pt"), "Continuation source fit is unbound")
    return fit


def next_batch(args, root, source, context, labeled, pool, method):
    fit = bind_source(source, context, labeled)
    menu_path = root / "selection.json"
    ordered_l = stable_hash(context.ids(labeled))
    ordered_u = stable_hash(context.ids(pool))
    if menu_path.exists():
        menu = pilot.read(menu_path)
        pilot.require((menu["ordered_L_sha256"], menu["ordered_U_sha256"], menu["checkpoint_sha256"])
                      == (ordered_l, ordered_u, fit["checkpoint_sha256"]), "Continuation selection binding changed")
        return menu
    started = time.perf_counter()
    banks, bank_costs = g.load_banks(args, source, context, fit, labeled, pool, args.proof)
    choice = trajectory_ivr(method, banks[:-1], labeled, pool)
    ids = context.ids(choice["selected_canonical_indices"])
    menu = {"method": method, "seed": context.seed, "budget": len(labeled), "ordered_L_sha256": ordered_l,
            "ordered_U_sha256": ordered_u, "checkpoint_sha256": fit["checkpoint_sha256"], "ids": ids,
            "positions": choice["selected_candidate_positions"], "audit": choice["audit"], "trace": choice["trace"],
            "banks": bank_costs, "selection_seconds": time.perf_counter() - started}
    seq._write_json_once(menu_path, menu)
    return menu


def trajectory(args, context, method, last_round):
    seed = context.seed
    root = args.output / method / f"seed_{seed}"
    root.mkdir(parents=True, exist_ok=True)
    start, _, labeled, pool, _, _ = g.archived_transition(args, context, 333)
    first = args.phase1 / f"seed_{seed}/L333"
    phase1_menu_path = first / "sealed_menu.json"
    first_menu = pilot.read(phase1_menu_path)["selected"][method]
    first_outcome = pilot.read(first / method / "result.json")
    source_arm = first_outcome["same_B32_reuse"] or method
    source = first / source_arm / "model"
    initial = first_outcome["start"]
    archive_initial = pilot.point(context, start["arrays"]["validation_predictions"])[METRIC]
    reported = [
        {"method": method, "seed": seed, "budget": 333, **initial,
         "archived_anchor_nrmse": archive_initial, "new_fits": 0},
        {"method": method, "seed": seed, "budget": 365, **first_outcome["candidate"],
         "source_selection_sha256": sha256_file(phase1_menu_path), "new_fits": 0},
    ]
    positions = pilot.cuda_locations(first_menu["ids"], context.ids(pool))
    labeled, pool = np.r_[labeled, pool[positions]], np.delete(pool, positions)
    if not (source / "trajectory/capture.json").exists():
        # A Phase 1 archived exact B32 has no within-fit snapshot. Recreate once on this device.
        _, local_truth = g.historical_labeled_truth(context, labeled)
        source = root / "round_01_replay/model"
        g.deadline(args)
        audit = g.fit_context(context, source, labeled, local_truth, method, 1)
        dev = g.cuda.predict(load_model(source / "best.pt", audit["checkpoint_state_hash"]), context,
                             context.roles["validation"])
        reported[1].update(pilot.point(context, dev), new_fits=1, training_seconds=audit["training_seconds"])
    bind_source(source, context, labeled)
    for new_round in range(2, last_round + 1):
        g.deadline(args)
        round_root = root / f"round_{new_round:02d}"
        round_root.mkdir(exist_ok=True)
        menu = next_batch(args, round_root, source, context, labeled, pool, method)
        ids = menu["ids"]
        positions = pilot.cuda_locations(ids, context.ids(pool))
        pilot.require(positions.tolist() == menu["positions"], "Continuation canonical position mismatch")
        store, known = g.historical_labeled_truth(context, labeled)
        store.freeze_acquisitions(ids)
        new_truth = store.reveal(ids, "after_acquisition_fit")
        seq._write_json_once(round_root / "reveal_receipt.json", {
            "selection_sha256": sha256_file(round_root / "selection.json"), "B32_ordered_sha256": stable_hash(ids),
            "label_access": store.audit[-1], "test_truth_access_count": 0,
        })
        labeled, pool = np.r_[labeled, pool[positions]], np.delete(pool, positions)
        source = round_root / "model"
        audit = g.fit_context(context, source, labeled, np.vstack((known, new_truth)), method, new_round)
        dev = g.cuda.predict(load_model(source / "best.pt", audit["checkpoint_state_hash"]), context,
                             context.roles["validation"])
        np.save(round_root / "validation_predictions.npy", dev, allow_pickle=False)
        result = {
            "method": method, "seed": seed, "budget": len(labeled), **pilot.point(context, dev),
            "new_fits": 1, "training_seconds": audit["training_seconds"],
            "selection_seconds": menu["selection_seconds"], "checkpoint_sha256": audit["checkpoint_sha256"],
            "source_selection_sha256": sha256_file(round_root / "selection.json"),
            "predictions_sha256": sha256_file(round_root / "validation_predictions.npy"),
        }
        seq._write_json_once(round_root / "result.json", result)
        reported.append(result)
        print(f"CONTINUOUS_ROUND_SEALED seed={seed} method={method} L{len(labeled)}", flush=True)
    return reported


def compare(args, data, last_round):
    stop = 333 + last_round * 32
    output = pd.DataFrame(data)
    output.to_csv(args.output / f"V5_per_round_L{stop}.csv", index=False)
    rows = []
    for (method, seed), subset in output.groupby(["method", "seed"]):
        expected = np.arange(333, stop + 1, 32)
        observed = subset.sort_values("budget")
        pilot.require(np.array_equal(expected, observed["budget"].to_numpy()), "Partial trajectory")
        archive = args.n0 / "trajectories" / f"N0-{seed}"
        baseline = []
        for index in range(last_round + 1):
            record = pilot.read(archive / f"round_{index:02d}/fit_receipt.json")
            pilot.require(record["active_labels"] == expected[index] and not record["test_truth_access_count"], "N0 archive invalid")
            baseline.append(record["validation"][METRIC])
        ours = observed[METRIC].to_numpy()
        diff = np.trapezoid(ours - baseline, x=expected) / (stop - 333)
        rows.append({"method": method, "seed": seed, "aulc_delta": float(diff),
                     "endpoint_delta": float(ours[-1] - baseline[-1]),
                     "candidate_endpoint": float(ours[-1]), "n0_endpoint": baseline[-1]})
    paired = pd.DataFrame(rows)
    paired.to_csv(args.output / f"V5_pairs_L{stop}.csv", index=False)
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("phase1", "output", "n0", "lease-root", "hardware-parity", "parity-source"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--deadline-unix", type=int, required=True)
    parser.add_argument("--wait-pid", type=int)
    parser.add_argument("--vjp-proof", type=Path)
    args = parser.parse_args()
    args.gradient_backend = "cpu_chunk"
    args.dual_best_projection = True
    if args.wait_pid:
        process = Path(f"/proc/{args.wait_pid}/stat")
        while time.time() + 240 < args.deadline_unix:
            try:
                status = process.read_text().rsplit(") ", maxsplit=1)[1][0]
            except FileNotFoundError:
                break
            if status == "Z":
                break
            time.sleep(10)
    args.output.mkdir(parents=True, exist_ok=True)
    decision = phase1_gate(args)
    seq._write_json_once(args.output / "phase2_decision.json", decision)
    if not decision["promoted"]:
        print(decision, flush=True)
        return
    g.deadline(args)
    check_inputs()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    uuid = g.cuda.bind_cuda_before_runtime(args.gpu)
    pilot.require(args.lease_root.name == uuid, "Continuation lease mismatch")
    legacy = g.cuda.legacy_adapter()
    with g.cuda.physical_gpu_lease(args.lease_root, args.gpu):
        _, packages = legacy.frozen_inputs()
        options = SimpleNamespace(source=args.parity_source, hardware_parity=args.hardware_parity)
        pilot.require(packages == pilot.read(args.hardware_parity)["packages"]
                      and _parity_ok(options, uuid, pilot.read(args.parity_source / "contract.json")), "Current device parity failed")
        device = legacy.configure_device()
        g.cuda.verified_cuda_uuid(device, uuid)
        args.proof = g.cuda.verified_vjp_proof(args.vjp_proof, torch.cuda.get_device_properties(device).name)
        gate = pilot.read(GATE)["phase2_gate_for_phase3"]
        with g.capture_epochs(), legacy.cuda_adapter(device), threadpool_limits(2):
            histories = []
            for method in decision["promoted"]:
                for seed in SEEDS:
                    context = seq.SequentialSeedContext(seed, seq._partition(seed), args.output / "contexts" / str(seed), PREREG)
                    histories.extend(trajectory(args, context, method, 3))
            paired = compare(args, histories, 3)
            promoted = []
            for method, rows in paired.groupby("method"):
                if (rows.aulc_delta.mean() <= -gate["minimum_mean_aulc_reduction"]
                        and (rows.aulc_delta < 0).sum() >= gate["minimum_improved_seeds"]
                        and rows.endpoint_delta.max() <= gate["maximum_worst_seed_endpoint_regression"]):
                    promoted.append(method)
            seq._write_json_once(args.output / "phase3_decision.json", {"promoted": promoted})
            histories = []
            for method in promoted:
                for seed in SEEDS:
                    context = seq.SequentialSeedContext(seed, seq._partition(seed), args.output / "contexts" / str(seed), PREREG)
                    histories.extend(trajectory(args, context, method, 10))
            if histories:
                compare(args, histories, 10)


if __name__ == "__main__":
    main()
