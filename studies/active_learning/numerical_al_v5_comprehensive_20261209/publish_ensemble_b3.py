"""Publish one complete B3 budget window from independently qualified seed shards."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json
from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from ..numerical_al_v3_long_horizon_20261129.phase_integrity import checked_array
from ..numerical_al_v3_long_horizon_20261129.run_v3 import b32_positions
from .merge_fixed_reference_shards import check, parity_for, read
from .run_ensemble_fusion import PHASES, SEEDS
from .summarize_geometry import run as summarize_geometry
from .summarize_runs import label_savings, paired, read_round, summarize

PHASE_NAMES = ("ensemble_early", "ensemble_middle")
THRESHOLDS = (.60, .55, .50, .45, .40, .35, .33, .30)
BASELINE = "ensemble_ivr_k3"


def transition(directory, identity, fit, labeled, pool, dev, ids, hardware, expected_k):
    selection_path = directory / "selection_receipt.json"
    selection = read(selection_path)
    reveal = read(directory / "reveal_receipt.json")
    acq = selection["acquisition_contract"]
    audit = acq["audit"]
    picked = selection["outgoing_ids"]
    event = reveal["label_access"]
    positions = b32_positions(picked, ids[pool].tolist())
    checkpoint = fit["fit"]
    check(all(selection.get(key) == reveal.get(key) == value for key, value in identity.items())
          and selection["fit_receipt_sha256"] == sha256_file(directory / "fit_receipt.json")
          and reveal["selection_receipt_sha256"] == sha256_file(selection_path)
          and stable_hash(picked) == reveal["selected_ids_ordered_hash"] == acq["selected_ids_ordered_hash"]
          and event["purpose"] == "after_acquisition_fit" and event["roles"] == "u0" and event["acquisitions_frozen"]
          and event["requested_rows"] == 32 and event["requested_ids_hash"] == ids_hash(picked),
          f"Missing chronological selection/reveal seal at {directory}")
    expected_input = {"method": identity["method"], "outer_seed": identity["seed"], "source_round": identity["round"],
                      "source_checkpoint_sha256": checkpoint["checkpoint_sha256"],
                      "source_checkpoint_state_hash": checkpoint["checkpoint_state_hash"],
                      "ordered_labeled_ids_hash": identity["labeled_ids_hash"],
                      "ordered_pool_ids_hash": identity["pool_ids_hash"], "ordered_reference_ids_hash": identity["pool_ids_hash"]}
    files = selection["files"]
    small_artifacts = ("contract.json", "committee_state.json", "auxiliary_fits.json", "selected_next_batch.csv")
    for name in small_artifacts:
        path = f"acquisition_artifacts/{name}"
        check(sha256_file(directory / path) == files[path] and (name == "contract.json" or acq["files"][path] == files[path]),
              f"Acquisition artifact differs at {directory / path}")
    artifact = directory / "acquisition_artifacts"
    state = read(artifact / "committee_state.json")
    state_sha = stable_hash(state)
    aux = selection["auxiliary_fits"]
    saved_batch = pd.read_csv(artifact / "selected_next_batch.csv", dtype={"sample_id": str})
    check(all(acq.get(key) == value for key, value in expected_input.items()) and read(artifact / "contract.json") == acq
          and saved_batch.sample_id.tolist() == picked and np.array_equal(saved_batch.pool_position, positions)
          and np.array_equal(saved_batch.canonical_index, pool[positions])
          and state_sha == audit["committee_state_sha256"] and state["qualified_device"] == hardware
          and state["outer_seed"] == identity["seed"] and state["source_round"] == identity["round"]
          and state["checkpoint_sha256"] == checkpoint["checkpoint_sha256"]
          and state["checkpoint_state_hash"] == checkpoint["checkpoint_state_hash"]
          and state["ordered_L_sha256"] == identity["labeled_ids_hash"]
          and state["ordered_U_sha256"] == identity["pool_ids_hash"]
          and state["ordered_validation_sha256"] == stable_hash(ids[dev].tolist()) and aux == read(artifact / "auxiliary_fits.json")
          and [row["member"] for row in aux] == list(range(1, expected_k))
          and audit["member_count"] == expected_k and audit["formal_evaluation_member"] == 0
          and all(row["state_sha256"] == state_sha and row["train_ids_hash"] == ids_hash(ids[labeled])
                  and row["validation_ids_hash"] == ids_hash(ids[dev]) and not row["test_truth_access_count"] for row in aux),
          f"Wrong committee state, member prefix, or B32 at {directory}")
    factors = audit["factor_diagnostics"]
    new_aux = sum(not row["reused"] for row in aux)
    check(new_aux == audit["new_auxiliary_fits"] and 0 <= factors["numerical_rank"] < expected_k,
          f"Auxiliary fit count or joint factor rank differs at {directory}")
    details = {**identity, "K": expected_k, "hardware_uuid": hardware["gpu_uuid"], "committee_state_sha256": state_sha,
               "fit_receipt_sha256": selection["fit_receipt_sha256"], "selection_receipt_sha256": sha256_file(selection_path),
               "new_auxiliary_fits": new_aux, "auxiliary_training_seconds": audit["new_auxiliary_training_seconds"],
               "selection_seconds": selection["elapsed_seconds"], "numerical_rank": factors["numerical_rank"],
               "effective_rank": factors["effective_rank"], "initial_risk": audit["initial_risk"], "final_risk": audit["final_risk"],
               "picked": picked}
    added = pool[positions]
    return (np.r_[labeled, added], pool[~np.isin(pool, added)]), details


def route(root, seed, method, origin, first, last, terminal_sha, hardware):
    source = read(root / "source.json")
    partition = formal_partition(seed)
    ids = partition.sort_values("canonical_index").sample_id.astype(str).to_numpy()
    l0, u0, dev = (partition.loc[partition.role.eq(role), "canonical_index"].to_numpy() for role in ("l0", "u0", "validation"))
    check(source["source_origin"] == origin and source["options"]["qualified_device"] == hardware,
          f"Source device or formal origin differs at {root}")
    points, selections, paths = [], [], []
    expected, initialization = None, None
    expected_k = int(method.split("_k")[1])
    for index in range(first, last + 1):
        directory = root / f"round_{index:02d}"
        path = directory / "fit_receipt.json"
        fit = read(path)
        point = read_round(path)
        labeled, pool, validation, predictions = (checked_array(directory, fit, name) for name in
            ("labeled_indices", "unlabeled_indices", "validation_indices", "validation_predictions"))
        budget = 333 + 32 * index
        identity = {"seed": seed, "method": method, "round": index, "active_labels": budget, "test_truth_access_count": 0,
                    "labeled_ids_hash": stable_hash(ids[labeled].tolist()), "pool_ids_hash": stable_hash(ids[pool].tolist())}
        checkpoint = fit["fit"]
        check(all(fit.get(k) == v for k, v in identity.items()) and len(labeled) == budget and np.array_equal(dev, validation)
              and predictions.shape == (len(dev), 6) and np.isfinite(predictions).all()
              and fit["reused_stage_a"] is (index == first) and not checkpoint.get(
                  "test_labels_used_for_fit_or_checkpoint_selection", checkpoint.get("test_truth_access_count", 1)),
              f"Fit and canonical support differ at {directory}")
        if index == first:
            check(all(source.get(k) == v for k, v in identity.items())
                  and checkpoint["checkpoint_sha256"] == source["checkpoint_sha256"]
                  and checkpoint["checkpoint_state_hash"] == source["checkpoint_state_hash"]
                  and source["source_receipt_sha256"] == fit["source_fit_receipt_sha256"]
                  and np.array_equal(l0, labeled[:len(l0)]) and np.array_equal(pool, u0[~np.isin(u0, labeled)])
                  and np.array_equal(np.sort(np.r_[labeled, pool]), np.sort(np.r_[l0, u0])),
                  f"Anchor does not match its frozen support at {root}")
            expected = (labeled, pool)
            initialization = checkpoint["initialization_seed"], checkpoint["initialization_hash"]
        else:
            check((checkpoint["outer_seed"], checkpoint["method"], checkpoint["round"], checkpoint["member"], checkpoint["train_rows"])
                  == (seed, method, index, 0, budget) and checkpoint["train_ids_hash"] == ids_hash(ids[labeled])
                  and checkpoint["validation_ids_hash"] == ids_hash(ids[dev])
                  and (checkpoint["initialization_seed"], checkpoint["initialization_hash"]) == initialization,
                  f"Member 0 support differs at {directory}")
        check(np.array_equal(labeled, expected[0]) and np.array_equal(pool, expected[1]) and fit["validation"]["all_outputs_finite"],
              f"Unsealed change to ordered L/U at {directory}")
        points.append({**point, "hardware_uuid": hardware["gpu_uuid"], "K": expected_k})
        paths.append(path)
        if index != last:
            expected, evidence = transition(directory, identity, fit, labeled, pool, dev, ids, hardware, expected_k)
            selections.append(evidence)
        else:
            check(sha256_file(path) == terminal_sha and not (directory / "selection_receipt.json").exists()
                  and not (directory / "reveal_receipt.json").exists(), f"Missing or nonterminal B3 seal at {directory}")
    return source, points, selections, paths


def collect(shards, phase, parity_paths, parity_source, expected_seeds):
    origin, first, last, methods = PHASES[phase]
    reference = read(parity_source / "contract.json")
    frame, acquisitions, sources, paths, cohort, fingerprint = [], [], [], [], {}, None
    for shard in shards:
        contract_path, complete_path = (shard / name for name in ("contract.json", "complete.json"))
        contract, complete = read(contract_path), read(complete_path)
        hardware = contract["qualified_device"]
        parity_for({"qualification": hardware}, parity_paths, parity_source, reference)
        seeds = contract["seeds"]
        signatures = complete["terminal_fit_sha256"]
        check(contract["phase"] == phase and contract["origin"] == origin
              and (contract["start"], contract["terminal"]) == (333 + first * 32, 333 + last * 32)
              and tuple(contract["methods"]) == methods and 0 < len(seeds) == len(set(seeds))
              and set(seeds) <= set(SEEDS) and not set(seeds) & cohort.keys() and not contract["test_truth_access_count"]
              and not complete["test_truth_access_count"] and complete["contract_sha256"] == sha256_file(contract_path)
              and complete["completed_main_fits"] == (last - first) * len(methods) * len(seeds)
              and set(signatures) == {f"{method}-{seed}" for seed in seeds for method in methods},
              f"Duplicate seeds, missing K values, or incomplete B3 phase at {shard}")
        scope = contract["stage_a_queue_sha256"], contract["source_sha256"], hardware["packages"]
        check(fingerprint in (None, scope), f"B3 source or software differs at {shard}")
        fingerprint = scope
        counted_aux = 0
        for seed in seeds:
            common = None
            for method in methods:
                key = f"{method}-{seed}"
                source, rows, choices, used = route(shard / "rounds" / key, seed, method, origin, first, last, signatures[key], hardware)
                relevant = tuple(source[f] for f in ("source_receipt_sha256", "checkpoint_sha256", "checkpoint_state_hash",
                    "labeled_ids_hash", "pool_ids_hash", "target_scales", "training", "context_hash"))
                check(common in (None, relevant), f"Committee arms lack a common origin for seed {seed}")
                common = relevant
                counted_aux += sum(row["new_auxiliary_fits"] for row in choices)
                frame.extend(rows)
                acquisitions.extend(choices)
                paths.extend(used)
            cohort[seed] = hardware["gpu_uuid"]
        check(counted_aux == complete["auxiliary_created_fits"], f"New auxiliary fit denominator differs at {shard}")
        sources.append({"phase_root": str(shard), "seeds": seeds, "qualified_device": hardware,
                        "contract_sha256": sha256_file(contract_path), "complete_sha256": sha256_file(complete_path),
                        "rounds_sha256": signatures, "auxiliary_created_fits": counted_aux})
    check(set(cohort) == set(expected_seeds), f"Sealed B3 seeds differ from the requested cohort: {sorted(cohort)}")
    return pd.DataFrame(frame), pd.DataFrame(acquisitions), sources, paths, cohort


def publish(args):
    check(not args.output.exists(), f"Use a fresh B3 report target at {args.output}")
    parity_paths = {sha256_file(path): path for path in args.parity}
    seeds = args.expect_seed or SEEDS
    check(len(seeds) == len(set(seeds)), "Expected B3 seeds must be distinct")
    for source in (*args.shard, args.parity_source, *[path.parent for path in args.parity]):
        check(not args.output.is_relative_to(source) and not source.is_relative_to(args.output), "Keep the B3 export independent of sealed inputs")
    points, acquisition, sources, fit_paths, cohort = collect(args.shard, args.phase, parity_paths, args.parity_source, seeds)
    areas, thresholds = summarize(points, THRESHOLDS)
    pairs, effects = paired(areas, BASELINE)
    overlaps = []
    for (_, budget, state), rows in acquisition.groupby(["seed", "active_labels", "committee_state_sha256"]):
        for left, right in combinations(rows.sort_values("K").to_dict("records"), 2):
            overlaps.append({"seed": left["seed"], "budget": budget, "committee_state_sha256": state,
                             "K_left": left["K"], "K_right": right["K"], "ordered_equal": left["picked"] == right["picked"],
                             "overlap": len(set(left["picked"]) & set(right["picked"]))})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{args.phase}-", dir=args.output.parent) as scratch:
        staged = Path(scratch) / "publish"
        staged.mkdir()
        tables = {"rounds": points, "aulc": areas, "thresholds": thresholds, "paired_aulc": pairs, "paired_effects": effects,
                  "paired_label_savings": label_savings(thresholds, BASELINE),
                  "committee_diagnostics": acquisition.drop(columns="picked"), "common_state_batch_overlap": pd.DataFrame(overlaps)}
        for name, table in tables.items():
            table.to_csv(staged / f"{name}.csv", index=False)
        if args.geometry:
            summarize_geometry(fit_paths, staged)
        atomic_json(staged / "idt_complete.json", {"phase": args.phase, "seeds": cohort, "source_shards": sources,
                    "completed_main_fits": int(points.main_fit_count.sum()), "completed_budget_points": len(points),
                    "auxiliary_created_fits": int(acquisition.new_auxiliary_fits.sum()), "common_state_overlap_pairs": len(overlaps),
                    "committee_baseline": BASELINE, "expected_seed_subset": list(seeds),
                    "additional_development_access_for_geometry": len(cohort) * 416 if args.geometry else 0,
                    "test_truth_access_count": 0, "new_paid_llm_calls": 0, "collector_sha256": sha256_file(Path(__file__))})
        manifest = [f"{sha256_file(path)}  ./{path.name}" for path in sorted(staged.iterdir())]
        (staged / "manifest.sha256").write_text("\n".join(manifest) + "\n")
        staged.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASE_NAMES, required=True)
    parser.add_argument("--shard", type=lambda path: Path(path).resolve(), action="append", required=True)
    parser.add_argument("--parity", type=lambda path: Path(path).resolve(), action="append", required=True)
    parser.add_argument("--parity-source", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--output", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--expect-seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--geometry", action="store_true", help="Recompute coverage and strict response on existing development support")
    args = parser.parse_args()
    with threadpool_limits(2):
        publish(args)


if __name__ == "__main__":
    main()
