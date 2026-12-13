"""Offline CPU audit of the actual Task D S/N decisions and development outcomes."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.qgeognn_al.data import eluent_descriptor
from src.qgeognn_al.active_learning_v2.protocol import stable_hash
from src.qgeognn_al.artifacts import sha256_file
from research.llm_numerical_revision_stagewise_20261206 import mechanism as base
from research.llm_numerical_revision_stagewise_20261206.mechanism import require, digest, read
from research.llm_numerical_overnight_20261205.summarize_task_d import geometry_rows
from studies.active_learning.numerical_al_v2_20261127.audit_purellm import strict_pairs, PHYSICAL_KEYS
from studies.active_learning.numerical_al_v2_20261127.posterior import gradient_posterior_factors

SEEDS = (157, 887, 2357, 6101, 12203)
NAMES = {"N": "A", "S": "B"}
CONDITIONS = ["PE/EA", "loading solvent", "Volume of loading solvent/ul", "loading_mass_band_mg",
              "Flow mL/min", "scaffold"]
BANK = "acquisition_artifacts/gradient_bank.npy"


def inputs():
    frame = base.molecular_covariates()
    descriptors = {v: tuple(eluent_descriptor(v)) for v in frame["PE/EA"].unique()}
    features = frame[base.MODEL_INPUT].copy()
    features["EA_fraction"] = frame["PE/EA"].map(descriptors)
    features["loading_amount_mg"] = features.loading_amount_mg.astype(np.float32)
    frame["model_key"] = features.groupby(list(features), dropna=False).ngroup()
    return frame


def features_before_outcome(seed, location, split, initial, sels):
    scientific = read(location["S"] / "llm_state.json")
    src, l, u, _, _ = initial
    packet = scientific["packet"]
    proof = scientific["provenance"]
    require(scientific["checkpoint"] == src["fit"]["checkpoint_sha256"]
            and proof["checkpoint_state_sha256"] == src["fit"]["checkpoint_state_hash"]
            and proof["ordered_L_sha256"] == src["labeled_ids_hash"]
            and proof["ordered_U_sha256"] == src["pool_ids_hash"]
            and packet["seed"] == seed and packet["round"] == 0 and packet["validation_test_records"] == 0
            and stable_hash({k: v for k, v in packet.items() if k != "packet_sha256"}) == packet["packet_sha256"],
            "Unbound Scientific packet")
    card = packet["candidates"]
    data = pd.DataFrame(card["rows"], columns=card["columns"]).set_index("id", verify_integrity=True)
    ids = split.iloc[u].sample_id
    require(len(ids) == len(data) == 2997 and set(ids) == set(data.index), "Candidate mismatch")
    data = data.loc[ids]
    predictions = [f"pred_{e}_q{q}_ml" for e in ("V1", "V2") for q in (10, 50, 90)]
    for arm, sel in sels.items():
        file = "selected_predictions.npy"
        pred = np.load(digest(location[arm]/file, sel["files"][file]), allow_pickle=False)
        require(np.allclose(data.loc[sel["outgoing_ids"], predictions], pred, rtol=0, atol=1e-4),
                f"Candidate predictions differ from sealed batch for {arm}")
    bank = np.load(digest(location["N"]/BANK, sels["N"]["files"][BANK]), allow_pickle=False)
    require(bank.shape == (3330, 2, 512) and np.isfinite(bank).all(), "Bank shape or finiteness")
    factors = gradient_posterior_factors(bank[len(l):], bank[:len(l)], prior_precision=1,
                                         observation_noise=np.eye(2))
    values = pd.DataFrame(index=data.index)
    values["ivr_variance"] = np.square(factors).sum(axis=(1, 2))
    for e in ("V1", "V2"):
        values[e + "_pred"] = data[f"pred_{e}_q50_ml"]
        values[e + "_width"] = data[f"pred_{e}_q90_ml"] - data[f"pred_{e}_q10_ml"]
    require(np.isfinite(values).all().all(), "Nonfinite prediction")
    return values.ge(values.quantile(.90), axis="columns"), packet["packet_sha256"]


def model_pairs(frame, labeled, batch, pairs):
    """Count strictly controlled pairs whose two model inputs actually differ."""
    selected = set(batch)
    comparable = {p["axis"]: [0, 0] for p in pairs}
    subset = frame.iloc[np.r_[labeled, batch]].dropna(subset=list(PHYSICAL_KEYS))
    for axis, left, right in strict_pairs(subset):
        for i, j in product(left, right):
            if i in selected or j in selected:
                comparable[axis][0] += 1
                comparable[axis][1] += int(frame.at[i, "model_key"] != frame.at[j, "model_key"])
    for p in pairs:
        total, visible = comparable[p["axis"]]
        require(total == p["batch_to_L_pairs"] + p["batch_internal_pairs"], "Strict pair mismatch")
        p.update(input_distinct=visible, input_identical=total-visible)


def audit_seed(root, frame, seed, results):
    split, anchor = base.split_and_anchor(seed)
    start, end, chosen, sels, loc = {}, {}, {}, {}, {}
    for arm, code in NAMES.items():
        path = root / "phase_D/rounds" / f"{code}-{seed}"
        loc[arm] = path / "round_00"
        start[arm] = base.load_round(loc[arm], split, seed, 333)
        end[arm] = base.load_round(path / "round_01", split, seed, 365)
        sels[arm], chosen[arm] = base.sealed_selection(loc[arm], split, start[arm], end[arm])
        check = anchor["initial_L333_checkpoint_sha256"]
        fit = start[arm][0]
        require(fit["fit"]["checkpoint_sha256"] == check == sels[arm]["acquisition_contract"]["source_checkpoint_sha256"]
                and fit["labeled_ids_hash"] == anchor["initial_ordered_L_sha256"]
                and fit["pool_ids_hash"] == anchor["initial_ordered_U_sha256"]
                and len(start[arm][3]) == len(end[arm][3]) == 416, "L333 mismatch")
        outcome = end[arm][0]["fit"]
        progress = read(path / "round_01/model/training_progress.json")
        require(fit["fit"]["initialization_hash"] == outcome["initialization_hash"] == anchor["initialization_state_sha256"]
                and fit["fit"]["input"]["training_config"]["seed"] == progress["training_seed"] == anchor["fit_shuffle_seed"]
                and fit["fit"]["input"]["endpoint_scales"] == anchor["endpoint_scale_ml"]
                and outcome["member"] == outcome["test_labels_used_for_fit_or_checkpoint_selection"] == 0,
                "L333 scales, initialization or training RNG mismatch")
    require(all(np.array_equal(left, right) for left, right in zip(start["S"][1:], start["N"][1:])),
            "Shared origin arrays differ")
    high, packet_sha = features_before_outcome(seed, loc, split, start["S"], sels)
    labeled = start["S"][1]
    initial = frame.iloc[labeled]
    results["initial"].append(dict(seed=seed, molecules=initial.canonical_smiles.nunique(),
                                   scaffolds=initial.scaffold.nunique(), model_inputs=initial.model_key.nunique(),
                                   EA_median=initial.EA_fraction.median(), mass_mg_median=initial.loading_amount_mg.median(),
                                   singletons=(initial.canonical_smiles.value_counts()==1).sum(),
                                   overlap_rows=len(set(chosen["S"]) & set(chosen["N"]))))
    for name, rows in {"L333": labeled, **chosen}.items():
        for axis in CONDITIONS:
            counts = frame.iloc[rows][axis].value_counts(dropna=False)
            for value, n in counts.items():
                results["distribution"].append(dict(seed=seed, arm=name, axis=axis, group=value, rows=n,
                                                     fraction=n/len(rows)))
    for arm, batch in chosen.items():
        sel = sels[arm]
        ids = sel["outgoing_ids"]
        coverage, pairs = geometry_rows(dict(seed=seed, arm=arm), loc[arm], start[arm][0], frame, ids)
        model_pairs(frame, labeled, batch, pairs)
        results["pairs"].extend(pairs)
        coverage.update({f"high_{name}_fraction": value for name, value in high.loc[ids].mean().items()})
        coverage.update(new_model_inputs=len(set(frame.iloc[batch].model_key) - set(initial.model_key)),
                        new_scaffolds=len(set(frame.iloc[batch].scaffold) - set(initial.scaffold)),
                        model_visible_strict_pairs=sum(p["input_distinct"] for p in pairs))
        results["batches"].append(coverage)
        files = {"start_fit": loc[arm]/"fit_receipt.json", "end_fit": loc[arm].parent/"round_01/fit_receipt.json",
                 "selection": loc[arm]/"selection_receipt.json", "reveal": loc[arm]/"reveal_receipt.json"}
        results["bindings"].append(dict(seed=seed, arm=arm, batch_set_sha256=stable_hash(sorted(ids)),
                                        ordered_batch_sha256=stable_hash(ids),
                                        start_checkpoint=start[arm][0]["fit"]["checkpoint_sha256"],
                                        end_checkpoint=end[arm][0]["fit"]["checkpoint_sha256"],
                                        candidate_packet=packet_sha, bank=sels["N"]["files"][BANK],
                                        **{key:sha256_file(path) for key,path in files.items()}))

    # No development truth enters the feature construction above. Validation only, after all choices.
    states = {"initial": start["N"], **end}
    dev = base.errors(frame, split, anchor, states)
    for arm, state in states.items():
        results["metrics"].append(dict(seed=seed, arm=arm, **state[0]["validation"]))
    dev["region"] = "all"
    dev["initial_top_decile"] = dev.initial_normalized_sq_error.rank(method="first", ascending=False) <= 42
    dev["seen_in_L333"] = dev.canonical_smiles.isin(initial.canonical_smiles)
    dev["molecule_coverage"] = "neither"
    dev["same_ratio_coverage"] = "neither"
    dev["same_input_coverage"] = "neither"
    for arm, batch in chosen.items():
        for group, keys in [("molecule_coverage", ["canonical_smiles"]),
                            ("same_ratio_coverage", ["canonical_smiles","EA_fraction"]),
                            ("same_input_coverage", ["model_key"])]:
            mask = pd.MultiIndex.from_frame(dev[keys]).isin(pd.MultiIndex.from_frame(frame.iloc[batch][keys]))
            dev.loc[mask, group] = np.where(dev.loc[mask, group] == "neither", arm, "both")
    dev["initial_tail_by_coverage"] = np.where(dev.initial_top_decile, "tail_", "body_") + dev.molecule_coverage
    for before, after in [("initial","S"), ("initial","N"), ("N","S")]:
        step = base.deltas(dev, before, after)
        results["concentration"].append(dict(seed=seed, before=before, after=after,
                                             **base.concentration(step, "initial")))
        for axis in ["region", *CONDITIONS, "initial_top_decile", "seen_in_L333", "molecule_coverage",
                     "initial_tail_by_coverage", "same_ratio_coverage", "same_input_coverage"]:
            for group, g in step.groupby(axis, observed=True, dropna=False):
                results["development"].append(dict(
                    seed=seed, before=before, after=after, axis=axis, group=group, n=len(g),
                    improving_rows=int((g.delta_normalized_sq_error > 0).sum()),
                    gain_V1_sse_ml2=g.delta_V1_sq_error_ml2.sum(), gain_V2_sse_ml2=g.delta_V2_sq_error_ml2.sum(),
                    initial_normalized_sse=g.initial_normalized_sq_error.sum(),
                    N_normalized_sse=g.N_normalized_sq_error.sum(), S_normalized_sse=g.S_normalized_sq_error.sum(),
                    gain_normalized_sse=g.delta_normalized_sq_error.sum(),
                    gain_per_row=g.delta_normalized_sq_error.mean()))
        if seed == 6101:
            for molecule, g in step.groupby("canonical_smiles"):
                results["molecule_groups"].append(dict(before=before, after=after, name=g.name.iloc[0],
                                                       n=len(g), in_L333=g.seen_in_L333.iloc[0], initial_tail_n=g.initial_top_decile.sum(),
                                                       matches_S_ratio=g.same_ratio_coverage.isin(["both", "S"]).sum(),
                                                       matches_N_ratio=g.same_ratio_coverage.isin(["both", "N"]).sum(),
                                                       exact_input_overlap=(g.same_input_coverage != "neither").sum(),
                                                       molecule_coverage=g.molecule_coverage.iloc[0],
                                                       gain_normalized_sse=g.delta_normalized_sq_error.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-d", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    results = {name: [] for name in ["initial", "distribution", "pairs", "batches", "bindings", "metrics",
                                     "development", "concentration", "molecule_groups"]}
    frame = inputs()
    for seed in SEEDS:
        audit_seed(args.task_d, frame, seed, results)
        print(f"Seed {seed} validated, 2 transitions and 416 development rows")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in results.items():
        pd.DataFrame(rows).to_csv(args.out / f"{name}.csv", index=False)
    print(f"Elapsed CPU-only wall {perf_counter()-start:.2f}s. Test, candidate labels, fits, new banks, API calls: 0")


if __name__ == "__main__":
    main()
