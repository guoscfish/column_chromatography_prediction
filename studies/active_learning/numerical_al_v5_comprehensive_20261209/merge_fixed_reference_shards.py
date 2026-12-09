"""Verify and merge independently sealed Task C seed shards for local analysis."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from research.scientific_active_learning_agent_20261207.track_b_purellm.runner import _parity_ok
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.training.predictor import atomic_json
from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from ..numerical_al_v3_long_horizon_20261129.phase_integrity import checked_array, verify_transition
from .run_fixed_reference import METHODS, SEEDS, WINDOWS, budget_round

METADATA = ("contract.json", "complete.json", "per_round.csv")
FIT_ARRAYS = ("labeled_indices", "unlabeled_indices", "validation_indices", "validation_predictions")
ACQUISITION = ("acquisition_artifacts/contract.json", "acquisition_artifacts/selected_next_batch.csv")
CONTRACT_SCOPE = ("mode", "window", "methods", "worker_sha256", "stage_a_sha256", "V3_completion_sha256", "batch_size")


def read(path):
    return json.loads(path.read_text())


def check(condition, details):
    if not condition:
        raise ValueError(details)


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def scope(root, mode):
    contract, terminal = (read(root / name) for name in METADATA[:2])
    seed = contract["seeds"]
    first, last = map(budget_round, WINDOWS[mode])
    check(contract["mode"] == mode and tuple(contract["window"]) == WINDOWS[mode]
          and tuple(contract["methods"]) == METHODS and 0 < len(seed) == len(set(seed))
          and set(seed) <= set(SEEDS) and seed == terminal["seeds"]
          and contract["batch_size"] == 32 and terminal["method_count"] == len(METHODS)
          and not contract["test_truth_access_count"] and not terminal["test_truth_access_count"]
          and not contract["paid_llm_calls"] and not terminal.get("paid_llm_calls", 0)
          and contract["maximum_main_fits"] == (last - first) * len(seed) * len(METHODS)
          and terminal["completed_points"] == (last - first + 1) * len(seed) * len(METHODS)
          and (mode == "late") == bool(contract["V3_completion_sha256"])
          and terminal["per_round_sha256"] == sha256_file(root / "per_round.csv"),
          f"Missing or inconsistent terminal Task C scope at {root}")
    return contract, terminal, first, last


def paths(mode, seeds):
    first, last = map(budget_round, WINDOWS[mode])
    yield from METADATA
    for seed in seeds:
        state = f"seed_{seed}"
        yield f"{state}/complete.json"
        for index in range(first, last):
            yield f"{state}/paired_round_{index:02d}.json"
        for method in METHODS:
            route = f"rounds/{state}/{method}"
            yield f"{route}/source.json"
            for index in range(first, last + 1):
                source = f"{route}/round_{index:02d}"
                yield f"{source}/fit_receipt.json"
                for name in FIT_ARRAYS:
                    yield f"{source}/{name}.npy"
                if index < last:
                    for name in ("selection_receipt.json", "reveal_receipt.json", *ACQUISITION):
                        yield f"{source}/{name}"


def manifest(root, mode):
    contract, _, _, _ = scope(root, mode)
    return tuple(paths(mode, contract["seeds"]))


def parity_manifest(path):
    receipt = read(path)
    check(path.name == "hardware_parity.json" and receipt["status"] == "PASS"
          and receipt["passed_seeds"] == list(SEEDS), f"Unqualified parity source at {path}")
    result = [path.name]
    for seed in SEEDS:
        name = f"seed_{seed}/seed_parity.json"
        check(sha256_file(path.parent / name) == receipt["per_seed_receipts_sha256"][str(seed)],
              f"Parity member seal differs at {path.parent / name}")
        result.append(name)
    return result


def parity_for(contract, parity_paths, parity_source, source_contract):
    qualification = contract["qualification"]
    gpu = qualification["gpu_uuid"]
    parity_path = parity_paths.get(qualification["hardware_parity_sha256"])
    check(parity_path is not None, f"No supplied physical qualification receipt matches {gpu}")
    parity = read(parity_path)
    options = SimpleNamespace(hardware_parity=parity_path, source=parity_source)
    check(Path(qualification["lease_file"]).parent.name == gpu and gpu.startswith("GPU-")
          and parity["packages"] == qualification["packages"] and parity["newly_revealed_candidate_labels"] == 0
          and parity["parity_refits"] == len(SEEDS) and _parity_ok(options, gpu, source_contract),
          f"Hardware proof or packages differ at {parity_path}")
    for seed in SEEDS:
        case = read(parity_path.parent / f"seed_{seed}" / "seed_parity.json")
        check(case["seed"] == seed and case["test_truth_access_count"] == 0
              and case["newly_revealed_candidate_labels"] == 0, f"Invalid access in {gpu} seed {seed} qualification")
    return parity_path


def verify_arm(root, seed, method, first, last, signatures, split):
    ids = split.sample_id.astype(str).to_numpy()
    l0, u0, dev = (split.loc[split.role.eq(role), "canonical_index"].to_numpy() for role in ("l0", "u0", "validation"))
    source = read(root / "source.json")
    scales = [source["target_scales"][endpoint] for endpoint in ("V1", "V2")]
    check(all(np.isfinite(value) and value > 0 for value in scales), f"Invalid fixed L333 scales at {root}")
    state, chosen, fit_hashes, initialization = None, {}, {}, None
    for index in range(first, last + 1):
        budget = 333 + 32 * index
        record = signatures[method, budget]
        directory = root / f"round_{index:02d}"
        fit_path = directory / "fit_receipt.json"
        fit = read(fit_path)
        fit_hash = sha256_file(fit_path)
        check(record["fit_sha256"] == fit_hash, f"Fit is not in the sealed denominator at {directory}")
        fit_hashes[index] = (fit_hash, fit)
        labeled, pool, dev_rows, predictions = (checked_array(directory, fit, name) for name in FIT_ARRAYS)
        check(labeled.shape == (budget,) and len(pool) + budget == len(l0) + len(u0)
              and np.array_equal(dev, dev_rows) and predictions.shape == (len(dev), 6) and np.isfinite(predictions).all(),
              f"Development artifact or active support shape differs at {directory}")
        identity = {"method": method, "seed": seed, "round": index, "active_labels": budget, "test_truth_access_count": 0,
                    "labeled_ids_hash": stable_hash(ids[labeled].tolist()), "pool_ids_hash": stable_hash(ids[pool].tolist())}
        check(all(fit.get(key) == value for key, value in identity.items()), f"Ordered state identity differs at {directory}")
        fitted = fit["fit"]
        fitted_init = fitted["initialization_seed"], fitted["initialization_hash"]
        if index == first:
            check(np.array_equal(labeled[:len(l0)], l0) and np.array_equal(pool, u0[~np.isin(u0, labeled)])
                  and np.array_equal(np.sort(np.r_[labeled, pool]), np.sort(np.r_[l0, u0]))
                  and source["checkpoint_sha256"] == fitted["checkpoint_sha256"]
                  and source["checkpoint_state_hash"] == fitted["checkpoint_state_hash"]
                  and source["source_receipt_sha256"] == fit["source_fit_receipt_sha256"]
                  and all(source.get(key) == value for key, value in identity.items()),
                  f"Anchor does not match its sealed formal origin at {root}")
            initialization = fitted_init
            state = labeled, pool
        check(np.array_equal(labeled, state[0]) and np.array_equal(pool, state[1])
              and fitted_init == initialization and fitted.get("test_labels_used_for_fit_or_checkpoint_selection",
                                                                fitted.get("test_truth_access_count")) == 0
              and fit["reused_stage_a"] is (index == first)
              and fit["files"]["model/best.pt"] == fitted["checkpoint_sha256"]
              and record["new_full_fit"] is (index > first and not fit.get("reused_identical_ordered_prefix", False))
              and all(fit["validation"][key] == record[key] for key in fit["validation"]) and fit["validation"]["all_outputs_finite"],
              f"Sealed fit labels, chronology, or development summary differs at {directory}")
        if index > first:
            expected_method = METHODS[0] if fit.get("reused_identical_ordered_prefix", False) else method
            check((fitted["outer_seed"], fitted["method"], fitted["round"], fitted["member"], fitted["train_rows"])
                  == (seed, expected_method, index, 0, budget)
                  and fitted["train_ids_hash"] == ids_hash(ids[labeled])
                  and fitted["validation_ids_hash"] == ids_hash(ids[dev]),
                  f"Trained state support differs from its seal at {directory}")
        if index == last:
            check(not any((directory / name).exists() for name in ("selection_receipt.json", "reveal_receipt.json")),
                  f"Terminal Task C fit already has an outgoing decision at {directory}")
            continue
        selection_path = directory / "selection_receipt.json"
        selection = read(selection_path)
        acquisition = selection["acquisition_contract"]
        check(all(sha256_file(directory / name) == selection["files"][name] for name in ACQUISITION)
              and read(directory / ACQUISITION[0]) == acquisition
              and acquisition["source_checkpoint_sha256"] == fitted["checkpoint_sha256"]
              and acquisition["source_checkpoint_state_hash"] == fitted["checkpoint_state_hash"]
              and acquisition["ordered_labeled_ids_hash"] == fit["labeled_ids_hash"]
              and acquisition["ordered_pool_ids_hash"] == fit["pool_ids_hash"]
              and acquisition["ordered_reference_ids_hash"] == stable_hash(ids[u0 if method == METHODS[1] else pool].tolist()),
              f"Selection differs from its sealed source at {directory}")
        with (directory / ACQUISITION[1]).open(newline="") as stream:
            expected_ids = [row["sample_id"] for row in csv.DictReader(stream)]
        check(expected_ids == selection["outgoing_ids"], f"Ordered B32 CSV differs from {selection_path}")
        next_l, next_u, count = verify_transition(directory, source, identity, fit_path, labeled, pool, ids, dev)
        check(count == 0, f"Unexpected Task C auxiliary fit at {directory}")
        state = next_l, next_u
        chosen[index] = (sha256_file(selection_path), selection["outgoing_ids"])
    return source, chosen, fit_hashes


def verify_seed(root, seed, mode, first, last):
    key = f"seed_{seed}"
    meta = root / key
    completed = read(meta / "complete.json")
    rows = completed["per_round_metrics"]
    signatures = {(row["method"], row["budget"]): row for row in rows}
    expected = {(method, 333 + 32 * i) for method in METHODS for i in range(first, last + 1)}
    check(completed["seed"] == seed and completed["mode"] == mode and not completed["test_truth_access_count"]
          and all(row["seed"] == seed for row in rows) and len(rows) == len(signatures) and set(signatures) == expected
          and completed["new_full_fits"] == sum(row["new_full_fit"] for row in rows)
          and len(completed["pair_seals_sha256"]) == last - first, f"Incomplete seed seal at {meta}")
    split = formal_partition(seed).sort_values("canonical_index")
    route = root / "rounds" / key
    current, fixed = (verify_arm(route / method, seed, method, first, last, signatures, split) for method in METHODS)
    common_keys = ("source_origin", "source_receipt_sha256", "checkpoint_sha256", "checkpoint_state_hash", "target_scales",
                   "training", "context_hash", "labeled_ids_hash", "pool_ids_hash")
    check(all(current[0][name] == fixed[0][name] for name in common_keys), f"Seed {seed} lacks a common anchor")
    equal_prefix = True
    for index, digest in zip(range(first, last), completed["pair_seals_sha256"], strict=True):
        path = meta / f"paired_round_{index:02d}.json"
        pair = read(path)
        (current_sha, current_ids), (fixed_sha, fixed_ids) = current[1][index], fixed[1][index]
        same = current_ids == fixed_ids
        equal_prefix = equal_prefix and same
        check(sha256_file(path) == digest and pair["seed"] == seed and pair["source_budget"] == 333 + 32 * index
              and pair["current_and_fixed_ordered_B32_equal"] is same and pair["reuse_next_fit"] is equal_prefix
              and not pair["test_truth_access_count"] and pair["arms"] == dict(zip(METHODS, (current_sha, fixed_sha))),
              f"Missing same-card ordered two-arm seal at {path}")
        next_fixed = fixed[2][index + 1][1]
        source_sha, next_current = current[2][index + 1]
        check(not next_current.get("reused_identical_ordered_prefix", False)
              and bool(next_fixed.get("reused_identical_ordered_prefix", False)) is equal_prefix
              and (not equal_prefix or (next_fixed["prefix_fit_source_sha256"] == source_sha
                   and next_fixed["two_arm_seal_sha256"] == digest
                   and next_fixed["fit"]["checkpoint_sha256"] == next_current["fit"]["checkpoint_sha256"])),
              f"Shared prefix or independent fit is unbound at {path}")
    return rows


def copy_checked(source, destination, expected):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    check(sha256_file(destination) == expected == sha256_file(source), f"Source changed during copy at {source}")


def merge(shards, mode, parity_files, parity_source, desired_seeds, output):
    parity_paths = {sha256_file(path): path for path in parity_files}
    source_contract = read(parity_source / "contract.json")
    check(not output.exists() and len(shards) == len(set(shards)), "Use distinct sealed shards and a fresh output")
    for source in (*shards, parity_source, *[path.parent for path in parity_files]):
        check(not output.is_relative_to(source) and not source.is_relative_to(output), "Keep output separate from frozen inputs")
    specs, all_rows, by_seed, packages, comparable = [], {}, {}, None, None
    for shard in shards:
        contract, terminal, first, last = scope(shard, mode)
        parity_path = parity_for(contract, parity_paths, parity_source, source_contract)
        fingerprint = {key: contract[key] for key in CONTRACT_SCOPE}
        binding = contract["qualification"]
        if comparable is None:
            comparable, packages = fingerprint, binding["packages"]
        check(fingerprint == comparable and binding["packages"] == packages, f"Scientific or software contract differs at {shard}")
        check(not set(contract["seeds"]) & all_rows.keys(), f"Duplicate seed across Task C shards at {shard}")
        files = {name: sha256_file(shard / name) for name in paths(mode, contract["seeds"])}
        rows = {seed: verify_seed(shard, seed, mode, first, last) for seed in contract["seeds"]}
        ordered = [row for seed in contract["seeds"] for row in rows[seed]]
        check((shard / "per_round.csv").read_bytes() == csv_bytes(ordered)
              and terminal["new_full_fits"] == sum(row["new_full_fit"] for row in ordered),
              f"Terminal CSV or fit ledger differs from seed seals at {shard}")
        index = len(specs) + 1
        specs.append((index, shard, contract, files, parity_path))
        by_seed.update({seed: {"shard": index, "gpu_uuid": binding["gpu_uuid"],
                              "hardware_parity_sha256": binding["hardware_parity_sha256"],
                              "seed_complete_sha256": files[f"seed_{seed}/complete.json"]} for seed in rows})
        all_rows.update(rows)
    check(set(all_rows) == set(desired_seeds), f"Sealed seeds {sorted(all_rows)} differ from requested {sorted(desired_seeds)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".task-c-merge-", dir=output.parent) as scratch:
        staging = Path(scratch) / "verified"
        staging.mkdir()
        receipts = []
        for index, shard, contract, files, parity_path in specs:
            for name, digest in files.items():
                relative = Path("provenance/shards") / f"shard_{index:02d}" / name if name in METADATA else Path(name)
                copy_checked(shard / name, staging / relative, digest)
            qualification = contract["qualification"]
            gpu = qualification["gpu_uuid"]
            hardware = staging / "provenance/parity" / gpu
            copy_checked(parity_path, hardware / "hardware_parity.json", qualification["hardware_parity_sha256"])
            members = read(parity_path)["per_seed_receipts_sha256"]
            for part_seed in SEEDS:
                name = f"seed_{part_seed}/seed_parity.json"
                copy_checked(parity_path.parent / name, hardware / name, members[str(part_seed)])
            receipts.append({"shard": index, "original_local_mirror": str(shard), "seeds": contract["seeds"],
                             "qualification": qualification, "files_sha256": files})
        parity_source_sha = sha256_file(parity_source / "contract.json")
        copy_checked(parity_source / "contract.json", staging / "provenance/parity_reference_contract.json", parity_source_sha)
        seeds = [seed for seed in SEEDS if seed in all_rows]
        rows = [row for seed in seeds for row in all_rows[seed]]
        (staging / "per_round.csv").write_bytes(csv_bytes(rows))
        atomic_json(staging / "contract.json", {**comparable, "seeds": seeds, "test_truth_access_count": 0,
                    "paid_llm_calls": 0, "qualification": {"gpu_uuid": None, "scope": "independent qualified seed shards"},
                    "maximum_main_fits": (last - first) * len(seeds) * len(METHODS), "merged_analysis_mirror": True})
        atomic_json(staging / "complete.json", {"seeds": seeds, "method_count": len(METHODS),
                    "completed_points": len(rows), "new_full_fits": sum(row["new_full_fit"] for row in rows),
                    "test_truth_access_count": 0, "per_round_sha256": sha256_file(staging / "per_round.csv")})
        atomic_json(staging / "merge_receipt.json", {"scope": "sealed analysis mirror, independent within-seed device pairs",
                    "merge_tool_sha256": sha256_file(Path(__file__)), "contract_sha256": sha256_file(staging / "contract.json"),
                    "complete_sha256": sha256_file(staging / "complete.json"), "parity_source_contract_sha256": parity_source_sha,
                    "declared_seeds": list(desired_seeds), "seeds": by_seed, "shards": receipts,
                    "new_fits": 0, "label_reads": 0, "sealed_test_label_reads": 0, "paid_llm_calls": 0})
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    merge_parser = commands.add_parser("merge", help="Verify sealed source shards and materialize an analysis mirror")
    listing = commands.add_parser("file-list", help="Print the explicit compact rsync file list for a terminal shard")
    parity_listing = commands.add_parser("parity-file-list", help="Print the six sealed files for one qualified GPU")
    for command in (merge_parser, listing):
        command.add_argument("--mode", choices=WINDOWS, required=True)
    listing.add_argument("--shard", type=Path, required=True)
    parity_listing.add_argument("--parity", type=Path, required=True)
    merge_parser.add_argument("--shard", type=Path, action="append", required=True)
    merge_parser.add_argument("--parity", type=Path, action="append", required=True)
    merge_parser.add_argument("--parity-source", type=Path, required=True)
    merge_parser.add_argument("--expect-seed", action="append", type=int, choices=SEEDS)
    merge_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "file-list":
        print("\n".join(manifest(args.shard, args.mode)))
    elif args.command == "parity-file-list":
        print("\n".join(parity_manifest(args.parity)))
    else:
        wanted = args.expect_seed or SEEDS
        if len(set(wanted)) != len(wanted):
            parser.error("Provide each expected seed once")
        merge([path.resolve() for path in args.shard], args.mode, [path.resolve() for path in args.parity],
              args.parity_source.resolve(), wanted, args.output.resolve())


if __name__ == "__main__":
    main()
