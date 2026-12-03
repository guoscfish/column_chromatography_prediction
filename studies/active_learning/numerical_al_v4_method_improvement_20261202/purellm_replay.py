"""Replay archived batch latent geometry and PureLLM-state selectors without fitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from src.qgeognn_al.active_learning_v2 import coverage, sequential_runner as seq
from src.qgeognn_al.active_learning_v2.protocol import ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA, SOURCE_GRAPH_CACHE
from ..numerical_al_v2_20261127.states import PREREG, load_model
from .fusion import build_fusion_geometry, select_from_fusion_geometry
from .history import (
    BUDGETS, METHODS, PURE, SEEDS, STUDY, V3, count_pairs, coverage_values, features,
    formal_partition, latent_values, read_json, read_v3, require, strict_pair_index, verify,
)


def archived_checkpoints(archive, fit_provenance, seed, budgets, temporary):
    requested = fit_provenance.loc[fit_provenance.seed.eq(seed) & fit_provenance.active_labels.isin(budgets)]
    paths = {}
    for relative, rows in requested.groupby("fit_archive"):
        members = {f"seed_{seed}/L{row.active_labels}/{'' if row.active_labels == 333 else 'fit/'}best.pt": row
                   for row in rows.itertuples()}
        with tarfile.open(archive / relative, mode="r|gz") as stored:
            for member in stored:
                if member.name not in members:
                    continue
                row = members[member.name]
                file = Path(temporary) / f"{seed}-{row.active_labels}.pt"
                with file.open("xb") as destination:
                    destination.write(stored.extractfile(member).read())
                verify(file, row.checkpoint_sha256)
                paths[row.active_labels] = (file, row)
    require(set(paths) == set(budgets), f"missing PureLLM checkpoint for seed {seed}")
    return paths


def replay_seed(context, history, features_only, checkpoints, *, counterfactual):
    seed = context.seed
    l0, u0 = (context.roles[role] for role in ("l0", "u0"))
    outer = np.r_[l0, u0]
    id_index = {sample_id: i for sample_id, i in zip(context.ids(outer), outer, strict=True)}
    contrasts = strict_pair_index(features_only.iloc[outer])
    molecules = features_only.canonical_smiles.to_numpy()
    rows = []
    labeled, pool = l0, u0
    for budget in BUDGETS[:-1]:
        record = history.loc[(seed, budget)]
        batch_ids = json.loads(record.ordered_ids)
        require(stable_hash(batch_ids) == record.ordered_ids_sha256, f"PureLLM {seed}/L{budget}: batch digest")
        actual = np.array([id_index[sample_id] for sample_id in batch_ids], dtype=int)
        lookup = {row: i for i, row in enumerate(pool.tolist())}
        actual_pos = np.array([lookup[index] for index in actual])
        if budget in checkpoints:
            file, provenance = checkpoints[budget]
            require(provenance.checkpoint_sha256 == record.source_checkpoint_sha256 and len(labeled) == budget,
                    f"PureLLM {seed}/L{budget}: archive checkpoint state binding")
            l_hash, u_hash = (stable_hash(context.ids(indices)) for indices in (labeled, pool))
            if budget != 333:
                require((l_hash, u_hash) == (provenance.fit_l_order_sha256, provenance.fit_u_order_sha256),
                        f"PureLLM {seed}/L{budget}: ordered L/U differ from bound fit")
            model = load_model(file, provenance.checkpoint_state_sha256).cpu()
            started = perf_counter()
            latent = coverage.extract_representations(model, context.atom, context.angle,
                                                       np.r_[labeled, pool], batch_size=128)
            inference_seconds = perf_counter() - started
            require(latent.shape == (len(outer), 128), f"PureLLM {seed}/L{budget}: latent shape")
            identity = {"seed": seed, "active_labels": budget, "checkpoint_sha256": provenance.checkpoint_sha256,
                        "tensor_state_sha256": provenance.checkpoint_state_sha256,
                        "ordered_L_sha256": l_hash, "ordered_U_sha256": u_hash,
                        "source_fit_device": provenance.fit_device, "inference_device": "cpu",
                        "inference_seconds": inference_seconds}
            rows.append({**identity, "selector": "actual_accepted_purellm", "alpha": None,
                         "batch_overlap": 32, "batch_jaccard": 1.0, "ordered_ids": record.ordered_ids,
                         **latent_values(latent[:budget], latent[budget:], actual_pos)})
            if counterfactual and budget in (333, 525, 813, 1005):
                geometry = build_fusion_geometry(features_only, latent, labeled, pool)
                reference = u0
                chemical_before = geometry.chemical_distances[budget:, :budget].min(axis=1)
                latent_before = geometry.latent_distances[budget:, :budget].min(axis=1)
                seen, accepted_set = set(molecules[labeled]), set(actual_pos)
                options = [("actual_accepted_purellm", None, actual_pos, 0.0)]
                for selector in ("coreset", "facility"):
                    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                        start = perf_counter()
                        proposal = select_from_fusion_geometry(
                            geometry, 32, alpha=alpha, selector=selector, reference_indices=reference,
                        )
                        options.append((selector, alpha, proposal.selected_pool_positions, perf_counter() - start))
                for selector, alpha, positions, selection_seconds in options:
                    chosen = pool[positions]
                    common = len(set(positions) & accepted_set)
                    picked = set(molecules[chosen])
                    rich = {"distinct_molecules": len(picked), "new_molecules": len(picked - seen),
                            "selection_wall_seconds": selection_seconds,
                            **coverage_values(chemical_before, geometry.chemical_distances[
                                budget:, budget + positions], positions, "current_L_scale_chemical"),
                            **coverage_values(latent_before, geometry.latent_distances[
                                budget:, budget + positions], positions, "same_state_latent")}
                    for contrast in count_pairs(contrasts, labeled, chosen, len(features_only)):
                        axis = contrast.pop("axis")
                        for field, value in contrast.items():
                            rich[f"{axis}_{field}"] = value
                    if selector == "actual_accepted_purellm":
                        rows[-1].update(rich)
                    else:
                        rows.append({**identity, **rich, "selector": selector, "alpha": alpha,
                                     "batch_overlap": common, "batch_jaccard": common / (64 - common),
                                     "ordered_ids": json.dumps(context.ids(chosen), separators=(",", ":"))})
        labeled = np.r_[labeled, actual]
        pool = np.delete(pool, actual_pos)
    return rows


def early_numerical(seed, context, history, checkpoints, numerical_records):
    rows = []
    for method in METHODS:
        if method in (PURE, "fixed_chemical32"):
            continue
        labeled, pool = (context.roles[role] for role in ("l0", "u0"))
        id_index = dict(zip(context.ids(np.r_[labeled, pool]), np.r_[labeled, pool], strict=True))
        for round_index, budget in enumerate(BUDGETS[:3]):
            key = (method, seed, budget)
            batch = history.loc[key]
            picked = json.loads(batch.ordered_ids)
            record = numerical_records[key]["v2_record"]
            l_ids, u_ids = context.ids(labeled), context.ids(pool)
            require(picked == record["outgoing_ids"] and stable_hash(picked) == batch.ordered_ids_sha256
                    and len(labeled) == budget and ids_hash(l_ids) == record["labeled_ids_hash"]
                    and ids_hash(u_ids) == record["pool_ids_hash"], f"{key}: early V2 state and batch binding")
            selected = np.array([id_index[sample_id] for sample_id in picked], dtype=int)
            lookup = {row: i for i, row in enumerate(pool.tolist())}
            positions = np.array([lookup[index] for index in selected])
            if round_index:
                relative = Path("windows") / f"{method}-{seed}" / f"round_{round_index:02d}"
                file = checkpoints / relative / "model/best.pt"
                fit = record["fit"]
                verify(file, fit["checkpoint_sha256"])
                require(fit["checkpoint_sha256"] == batch.source_checkpoint_sha256
                        and fit["train_ids_hash"] == ids_hash(l_ids)
                        and not fit["test_labels_used_for_fit_or_checkpoint_selection"],
                        f"{key}: checkpoint, sources, or label binding changed")
                l_hash, u_hash = stable_hash(l_ids), stable_hash(u_ids)
                source_contract_path = checkpoints / relative / "acquisition_artifacts/contract.json"
                verify(source_contract_path, record["files"]["acquisition_artifacts/contract.json"])
                source = read_json(source_contract_path)
                if method == "cw_lcmd":
                    inputs = source["input"]
                    order_ok = inputs["ordered_current_ids_hash"] == stable_hash(l_ids + u_ids)
                    checkpoint_sha = inputs["evaluation_checkpoint_sha256"]
                    state_sha = inputs["evaluation_checkpoint_state_hash"]
                else:
                    order_ok = (source["ordered_labeled_ids_hash"], source["ordered_pool_ids_hash"]) == (l_hash, u_hash)
                    checkpoint_sha, state_sha = source["source_checkpoint_sha256"], source["source_checkpoint_state_hash"]
                require(order_ok and source["selected_ids_ordered_hash"] == batch.ordered_ids_sha256
                        and checkpoint_sha == fit["checkpoint_sha256"] and state_sha == fit["checkpoint_state_hash"],
                        f"{key}: V2 acquisition state is different")
                model = load_model(file, fit["checkpoint_state_hash"]).cpu()
                started = perf_counter()
                latent = coverage.extract_representations(model, context.atom, context.angle,
                                                           np.r_[labeled, pool], batch_size=128)
                duration = perf_counter() - started
                require(latent.shape == (len(labeled) + len(pool), 128), f"{key}: latent shape")
                rows.append({"method": method, "seed": seed, "active_labels": budget,
                             "checkpoint_sha256": fit["checkpoint_sha256"], "tensor_state_sha256": fit["checkpoint_state_hash"],
                             "ordered_L_sha256": l_hash, "ordered_U_sha256": u_hash, "ordered_ids": batch.ordered_ids,
                             "selector": "actual_accepted_numerical", "inference_device": "cpu",
                             "ordering_evidence": "sealed acquisition contract",
                             "inference_seconds": duration, **latent_values(latent[:budget], latent[budget:], positions)})
            labeled = np.r_[labeled, selected]
            pool = np.delete(pool, positions)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--purellm-archive", type=Path)
    inputs.add_argument("--early-numerical-checkpoints", type=Path)
    parser.add_argument("--behavior", type=Path, default=STUDY / "behavior")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--budgets", nargs="+", type=int, choices=BUDGETS[:-1], default=[333, 525, 813, 1005])
    parser.add_argument("--skip-counterfactual", action="store_true")
    args = parser.parse_args()
    v3_config = read_json(V3 / "FROZEN_CONFIG.json")
    verify(SOURCE_GRAPH_CACHE, v3_config["graph_cache_sha256"])
    verify(SOURCE_DATA, v3_config["source_data_sha256"])
    prior = read_json(args.behavior / "receipt.json")
    for name in ("purellm_fit_provenance.csv", "accepted_batch_ids.csv"):
        verify(args.behavior / name, prior["artifacts_sha256"][name])
    history = pd.read_csv(args.behavior / "accepted_batch_ids.csv")
    rows = []
    args.scratch.mkdir(parents=True, exist_ok=True)
    if args.early_numerical_checkpoints is not None:
        _, selections, _ = read_v3()
        history = history.set_index(["method", "seed", "active_labels"], verify_integrity=True)
        for seed in args.seeds:
            context = seq.SequentialSeedContext(seed, formal_partition(seed), args.scratch / f"context_{seed}", PREREG)
            rows.extend(early_numerical(seed, context, history, args.early_numerical_checkpoints, selections))
            print(f"verified early numerical {seed}: {len(rows)} accumulated records", flush=True)
        checkpoint_reads = 10 * len(args.seeds)
    else:
        fit_provenance = pd.read_csv(args.behavior / "purellm_fit_provenance.csv")
        history = history[history.method.eq(PURE)].set_index(["seed", "active_labels"], verify_integrity=True)
        metadata = features()
        with TemporaryDirectory(prefix="purellm-replay-", dir=args.scratch) as directory:
            for seed in args.seeds:
                context = seq.SequentialSeedContext(seed, formal_partition(seed), args.scratch / f"context_{seed}", PREREG)
                paths = archived_checkpoints(args.purellm_archive, fit_provenance, seed, args.budgets, directory)
                rows.extend(replay_seed(context, history, metadata, paths, counterfactual=not args.skip_counterfactual))
                print(f"verified PureLLM {seed}: {len(paths)} frozen states, {len(rows)} accumulated records", flush=True)
        checkpoint_reads = len(args.seeds) * len(args.budgets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    receipt = {"checkpoint_inferences": checkpoint_reads, "rows": len(rows),
                      "cpu_torch": torch.__version__, "new_fits": 0, "new_api_calls": 0,
                      "original_test_labels_used": 0, "unrevealed_candidate_labels_used": 0,
                      "csv_sha256": sha256_file(args.output)}
    text = json.dumps(receipt, indent=2) + "\n"
    args.output.with_suffix(".receipt.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
