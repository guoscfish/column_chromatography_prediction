"""Replay sealed acquisition states with no QGeoGNN fitting or new label reveal."""

import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2 import coverage
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore, ids_hash, stable_hash
from src.qgeognn_al.artifacts import sha256_file
from src.qgeognn_al.resources import SOURCE_DATA
from src.qgeognn_al.training.predictor import atomic_json

from ..numerical_al_v2_20261127.audit_purellm import geometry_pairs
from ..numerical_al_v2_20261127.summarize_local_response import features
from ..numerical_al_v3_long_horizon_20261129.admission import formal_partition
from ..numerical_al_v3_long_horizon_20261129.phase_integrity import checked_array

from .facility import select_latent_facility
from .fusion import build_fusion_geometry, select_from_fusion_geometry
from .ivr import compare_references, select_gradient_ivr
from .residuals import grouped_ridge_oof, noise_models

STUDY = Path(__file__).resolve().parent
CONFIG = json.loads((STUDY / "FROZEN_CONFIG.json").read_text())
METHODS = ("gradient_ivr32", "core_set32")


def read(path):
    return json.loads(path.read_text())


def assert_digest(path, digest):
    if sha256_file(path) != digest:
        raise RuntimeError(f"archived digest mismatch: {path}")


def read_state(v3, stage, baseline, method, seed, budget, l0, u0, ids):
    index = (budget - CONFIG["initial_labels"]) // CONFIG["batch_size"]
    latent_method = "fixed_chemical32" if index == 0 else method
    directory = v3 / "rounds" / f"{latent_method}-{seed}" / f"round_{index:02d}"
    fit_path = directory / "fit_receipt.json"
    fit = read(fit_path)
    validation_entry = baseline.loc[(latent_method, seed, budget)]
    assert_digest(fit_path, validation_entry.fit_receipt_sha256)
    assert_digest(directory / "model/best.pt", fit["fit"]["checkpoint_sha256"])
    if fit["fit"]["checkpoint_sha256"] != validation_entry.checkpoint_sha256:
        raise RuntimeError("checkpoint identity differs from the published V3 result")
    if fit["test_truth_access_count"] or fit["active_labels"] != budget:
        raise RuntimeError("history fit has wrong access count or label budget")
    labeled = checked_array(directory, fit, "labeled_indices")
    pool = checked_array(directory, fit, "unlabeled_indices")
    latent = checked_array(directory, fit, "latent")
    l_hash, u_hash = (stable_hash(ids[rows].tolist()) for rows in (labeled, pool))
    if (not np.array_equal(labeled[:len(l0)], l0)
            or not np.array_equal(pool, u0[~np.isin(u0, labeled[len(l0):])])
            or len(set(labeled)) != budget or len(labeled) != budget
            or latent.shape != (len(labeled) + len(pool), 128)
            or (l_hash, u_hash) != (fit["labeled_ids_hash"], fit["pool_ids_hash"])):
        raise RuntimeError("history state does not match the ordered canonical protocol")

    if index:
        selected_dir = directory
        selection = read(directory / "selection_receipt.json")
        assert_digest(directory / "fit_receipt.json", selection["fit_receipt_sha256"])
        if sha256_file(directory / "selection_receipt.json") != baseline.attrs["selections"].loc[
            (method, seed, budget), "selection_receipt_sha256"
        ]:
            raise RuntimeError("history selection differs from the published V3 result")
    else:
        selected_dir = stage / "windows" / f"{method}-{seed}" / "round_00"
        selection_path = selected_dir / "round_receipt.json"
        assert_digest(selection_path, baseline.attrs["early"][(method, seed)])
        selection = read(selection_path)
        if selection["fit"]["checkpoint_state_hash"] != fit["fit"]["checkpoint_state_hash"]:
            raise RuntimeError("inherited L333 state is not the common anchor")

    contract_path = selected_dir / "acquisition_artifacts/contract.json"
    assert_digest(contract_path, selection["files"]["acquisition_artifacts/contract.json"])
    contract = read(contract_path)
    archived_l_hash, archived_u_hash = (l_hash, u_hash) if index else (ids_hash(ids[labeled]), ids_hash(ids[pool]))
    if (selection["test_truth_access_count"]
            or selection["labeled_ids_hash"] != archived_l_hash or selection["pool_ids_hash"] != archived_u_hash
            or contract["ordered_labeled_ids_hash"] != l_hash or contract["ordered_pool_ids_hash"] != u_hash
            or contract["source_checkpoint_sha256"] != fit["fit"]["checkpoint_sha256"]
            or contract["source_checkpoint_state_hash"] != fit["fit"]["checkpoint_state_hash"]
            or contract["selected_ids_ordered_hash"] != stable_hash(selection["outgoing_ids"])):
        raise RuntimeError("acquisition bank does not bind this specific ordered L/U and checkpoint")

    bank, scores = None, None
    if method == "gradient_ivr32":
        for name in ("gradient_bank.npy", "singleton_scores.csv"):
            relative = "acquisition_artifacts/" + name
            assert_digest(selected_dir / relative, selection["files"][relative])
        bank = np.load(selected_dir / "acquisition_artifacts/gradient_bank.npy", allow_pickle=False)
        scores = pd.read_csv(selected_dir / "acquisition_artifacts/singleton_scores.csv", dtype={"sample_id": str})
        if bank.shape != (3330, 2, 512) or scores.sample_id.tolist() != ids[pool].tolist():
            raise RuntimeError("gradient bank or singleton scores differ from the ordered state")
    return labeled, pool, latent, fit, selection["outgoing_ids"], bank, scores


def covariate_shift(data, pool, u0):
    fields = ["canonical_smiles", "EA_fraction", "V/ul", "Volume of loading solvent/ul", "loading solvent"]
    result = []
    for field in fields:
        current = data.iloc[pool][field].value_counts(normalize=True, dropna=False)
        fixed = data.iloc[u0][field].value_counts(normalize=True, dropna=False)
        common = current.index.union(fixed.index)
        difference = current.reindex(common, fill_value=0) - fixed.reindex(common, fill_value=0)
        result.append({"covariate": field, "total_variation": float(difference.abs().sum() / 2),
                       "current_levels": len(current), "fixed_levels": len(fixed)})
    return result


def batch_geometry(data, geometry, labeled, pool, u0, picked, identity, name, elapsed):
    n = len(labeled)
    ref_lookup = {index: row for row, index in enumerate(np.r_[labeled, pool])}
    current_rows = np.arange(n, n + len(pool))
    reference = {"current_u": current_rows, "fixed_u0": [ref_lookup[index] for index in u0]}
    chosen = n + np.asarray(picked)
    source = data.iloc[labeled]
    features = data.iloc[pool[picked]]
    record = {
        **identity, "selector": name, "selection_seconds": elapsed,
        "selected_ids": json.dumps(features.sample_id.tolist()),
        "distinct_molecules": features.canonical_smiles.nunique(),
        "new_molecules": len(set(features.canonical_smiles) - set(source.canonical_smiles)),
    }
    for field in ("EA_fraction", "V/ul", "Volume of loading solvent/ul", "loading solvent"):
        record[f"selected_levels_{field}"] = features[field].nunique()
    for representation, distance in (("chemical", geometry.chemical_distances), ("latent", geometry.latent_distances)):
        record[f"{representation}_batch_mean_pair_distance"] = float(
            distance[np.ix_(chosen, chosen)][np.triu_indices(len(chosen), 1)].mean()
        )
        for ref, rows in reference.items():
            before = distance[rows, :n].min(axis=1)
            after = np.minimum(before, distance[np.ix_(rows, chosen)].min(axis=1))
            for key, values in (("before", before), ("after", after)):
                prefix = f"{representation}_{ref}_{key}"
                record[f"{prefix}_mean"] = float(values.mean())
                record[f"{prefix}_p90"] = float(np.quantile(values, 0.9))
                record[f"{prefix}_max"] = float(values.max())
    radius = geometry.latent_distances[n:, :n].min(axis=1)
    record["outlier_fraction_at_pool_p95"] = float((radius[picked] > np.quantile(radius, .95)).mean())
    pair_rows = [{**identity, "selector": name, **pair} for pair in geometry_pairs(data, labeled, pool[picked])]
    return record, pair_rows


def audit_seed(args, seed, baseline, data):
    partition = formal_partition(seed)
    if partition.sample_id.tolist() != data.sample_id.tolist():
        raise RuntimeError("canonical feature table and frozen split differ")
    ids = data.sample_id.to_numpy()
    l0, u0 = (partition.loc[partition.role.eq(role), "canonical_index"].to_numpy(int) for role in ("l0", "u0"))
    result = {key: [] for key in ("states", "batches", "pairs", "shift", "posterior", "reference_spectra")}
    for method in METHODS:
        for budget in CONFIG["frozen_budgets"]:
            started = time.perf_counter()
            identity = {"source_method": method, "seed": seed, "budget": budget}
            labeled, pool, latent, fit, archived, bank, scores = read_state(
                args.v3, args.stage_a, baseline, method, seed, budget, l0, u0, ids,
            )
            state = {**identity, "checkpoint_sha256": fit["fit"]["checkpoint_sha256"],
                     "checkpoint_state_hash": fit["fit"]["checkpoint_state_hash"]}
            if method == "gradient_ivr32":
                t0 = time.perf_counter()
                comparison = compare_references(bank, labeled, pool, u0)
                current, fixed = comparison.pop("current"), comparison.pop("fixed")
                if not np.allclose(current["initial_scores"], scores.singleton_score, rtol=1e-10, atol=1e-12):
                    raise RuntimeError("historical Gradient-IVR singleton scores failed replay")
                if ids[current["selected_canonical_indices"]].tolist() != archived:
                    raise RuntimeError("historical Gradient-IVR B32 failed exact same-state replay")
                for field in ("moment_spectrum_current", "moment_spectrum_fixed"):
                    result["reference_spectra"].append({**identity, "target": field,
                                                        "eigenvalues": json.dumps(comparison.pop(field))})
                state.update({**comparison, "baseline_exact": True, "ivr_comparison_seconds": time.perf_counter() - t0})
                audited = {"current_ivr": current["selected_candidate_positions"],
                           "fixed_ivr": fixed["selected_candidate_positions"]}

                if budget in (333, 813):
                    store = RestrictedLabelStore(SOURCE_DATA, partition)
                    truth = store.reveal(ids[l0].tolist(), "initial_fit")
                    picked = ids[labeled[len(l0):]].tolist()
                    if picked:
                        store.freeze_acquisitions(picked)
                        truth = np.vstack((truth, store.reveal(picked, "after_acquisition_fit")))
                    scale = read(args.v3 / "rounds" / f"{method}-{seed}" / "source.json")["target_scales"]
                    normalized = truth / [scale["V1"], scale["V2"]]
                    groups = data.iloc[labeled].canonical_smiles.to_numpy()
                    proxy = grouped_ridge_oof(latent[:budget], normalized, groups, seed=seed)
                    noise, audit = noise_models(proxy["normalized_residuals"], molecule_groups=groups)
                    for name, covariance in noise.items():
                        replay = current if name == "R0" else select_gradient_ivr(
                            bank, labeled, pool, observation_noise=covariance,
                        )
                        result["posterior"].append({
                            **identity, "noise": name, "matrix": covariance.tolist(),
                            "condition_number": float(np.linalg.cond(covariance)),
                            "overlap_r0": len(set(replay["selected_canonical_indices"]) &
                                              set(current["selected_canonical_indices"])),
                            "singleton_spearman_r0": float(spearmanr(
                                current["initial_scores"], replay["initial_scores"],
                            ).statistic),
                            "proxy_grouped_ridge_audit": proxy["audit"], "noise_audit": audit,
                        })
            else:
                audited = {}

            t0 = time.perf_counter()
            core = coverage.coreset_tp_select(latent[budget:], latent[:budget], CONFIG["batch_size"])
            core_seconds = time.perf_counter() - t0
            if method == "core_set32":
                if ids[pool[core]].tolist() != archived:
                    raise RuntimeError("historical Core-set B32 failed exact same-state replay")
                state["baseline_exact"] = True

            geometry = build_fusion_geometry(data, latent, labeled, pool)
            batches = [(name, np.asarray(positions), None) for name, positions in audited.items()]
            batches.append(("core_set", core, core_seconds))
            facility_batches = {}
            for name, rows in (("facility_u", None), ("facility_fixed", u0)):
                t0 = time.perf_counter()
                choice = select_latent_facility(latent, labeled, pool, CONFIG["batch_size"], reference_indices=rows)
                positions = np.asarray(choice.selected_pool_positions)
                facility_batches[name] = set(positions)
                batches.append((name, positions, time.perf_counter() - t0))
            state["geometry_wall_seconds"] = geometry.latent_wall_seconds + geometry.chemical_wall_seconds
            state["geometry_matrix_bytes"] = geometry.latent_distances.nbytes + geometry.chemical_distances.nbytes
            state["facility_batch_overlap"] = len(facility_batches["facility_u"] & facility_batches["facility_fixed"])
            for alpha in CONFIG["fusion"]["diagnostic_alpha"]:
                for selector in ("coreset", "facility"):
                    if alpha == 1:
                        continue
                    t0 = time.perf_counter()
                    choice = select_from_fusion_geometry(
                        geometry, CONFIG["batch_size"], alpha=alpha, selector=selector, reference_indices=u0,
                    )
                    batches.append((f"{selector}_alpha_{alpha}", np.asarray(choice.selected_pool_positions),
                                    time.perf_counter() - t0))
            for name, positions, elapsed in batches:
                metric, pairs = batch_geometry(data, geometry, labeled, pool, u0, positions, identity, name, elapsed)
                result["batches"].append(metric)
                result["pairs"].extend(pairs)
            result["shift"].extend({**identity, **record} for record in covariate_shift(data, pool, u0))
            state["wall_seconds"] = time.perf_counter() - started
            result["states"].append(state)
            print(f"sealed-state replay {method} seed={seed} L{budget}: {state['wall_seconds']:.1f}s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("v3", "stage-a", "published", "output"):
        parser.add_argument(f"--{option}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--seed", type=int, choices=CONFIG["seeds"], required=True)
    args = parser.parse_args()
    if any(args.output.is_relative_to(source) or source.is_relative_to(args.output)
           for source in (args.v3, args.stage_a, args.published)):
        raise RuntimeError("diagnostic output must be independent from archived input")
    receipt = args.output / f"seed_{args.seed}.json"
    baseline = pd.read_csv(args.published / "per_round.csv").set_index(["method", "seed", "active_labels"])
    baseline.attrs["selections"] = pd.read_csv(args.published / "batches.csv").set_index(["method", "seed", "active_labels"])
    early = read(STUDY / "STAGE_A_REFERENCE.json")
    baseline.attrs["early"] = {(method, args.seed): early[f"{method}-{args.seed}"] for method in METHODS}
    data = features()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"seed_{args.seed}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if receipt.is_file():
            return
        with threadpool_limits(limits=2):
            result = audit_seed(args, args.seed, baseline, data)
        atomic_json(receipt, {
            **result, "seed": args.seed, "frozen_config_sha256": sha256_file(STUDY / "FROZEN_CONFIG.json"),
            "implementation_sha256": {name: sha256_file(STUDY / name)
                                      for name in ("frozen.py", "facility.py", "fusion.py", "ivr.py", "residuals.py")},
            "new_qgeognn_fits": 0, "new_label_reveals": 0, "test_truth_access_count": 0,
        })


if __name__ == "__main__":
    main()
