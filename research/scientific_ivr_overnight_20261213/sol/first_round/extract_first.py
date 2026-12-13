"""Run on the archive host, emitting only group summaries and checksums."""
from collections import defaultdict
from itertools import combinations
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

import extract
from extract import (inputs, SEEDS, base, require, read, digest, sha256_file, stable_hash,
                     BANK, gradient_posterior_factors, geometry_rows, model_pairs)
from research.llm_numerical_revision_stagewise_20261206.revision import BatchEvaluator


SOL = Path(os.environ["SOL"])
TASK = Path(os.environ["SOURCE"]) / "phase_D/rounds"
ARMS = ("S", "Sol", "N")
DIFFS = (("Sol", "S"), ("Sol", "N"), ("N", "S"))


def sealed(seed, split, anchor, out):
    roots = {"S": TASK / f"B-{seed}", "N": TASK / f"A-{seed}", "Sol": SOL / f"rounds/S-{seed}"}
    paths = {arm: root / "round_00" for arm, root in roots.items()}
    start, end, sels, chosen = {}, {}, {}, {}
    for arm in ARMS:
        root = roots[arm]
        src, dst = paths[arm], root / "round_01"
        start[arm] = base.load_round(src, split, seed, 333)
        end[arm] = base.load_round(dst, split, seed, 365)
        sels[arm], chosen[arm] = base.sealed_selection(src, split, start[arm], end[arm])
        initial, final = start[arm][0], end[arm][0]
        ids = sels[arm]["outgoing_ids"]
        progress = read(dst / "model/training_progress.json")
        require(initial["fit"]["checkpoint_sha256"] == anchor["initial_L333_checkpoint_sha256"]
                == sels[arm]["acquisition_contract"]["source_checkpoint_sha256"]
                and initial["labeled_ids_hash"] == anchor["initial_ordered_L_sha256"]
                and initial["pool_ids_hash"] == anchor["initial_ordered_U_sha256"]
                and len(start[arm][3]) == len(end[arm][3]) == 416
                and initial["fit"]["initialization_hash"] == final["fit"]["initialization_hash"]
                == anchor["initialization_state_sha256"]
                and initial["fit"]["input"]["training_config"]["seed"] == progress["training_seed"]
                == anchor["fit_shuffle_seed"]
                and initial["fit"]["input"]["endpoint_scales"] == anchor["endpoint_scale_ml"]
                and final["fit"]["member"] == final["fit"]["test_labels_used_for_fit_or_checkpoint_selection"] == 0,
                f"{seed}/{arm} origin, fit, RNG or validation mismatch")
        for path, receipt in ((src, initial), (dst, final)):
            digest(path / "model/best.pt", receipt["fit"]["checkpoint_sha256"])
        hashes = dict(seed=seed, arm=arm, batch_set_sha256=stable_hash(sorted(ids)),
                      ordered_batch_sha256=stable_hash(ids), start_checkpoint=initial["fit"]["checkpoint_sha256"],
                      end_checkpoint=final["fit"]["checkpoint_sha256"], start_fit=sha256_file(src / "fit_receipt.json"),
                      end_fit=sha256_file(dst / "fit_receipt.json"), selection=sha256_file(src / "selection_receipt.json"),
                      reveal=sha256_file(src / "reveal_receipt.json"))
        if arm == "Sol":
            sol = read(SOL / f"receipts/seed_{seed}_L365.json")
            require((sol["seed"], sol["round"], sol["budget"], sol["model"], sol["effort"],
                     sol["test_truth_access_count"], sol["new_fits"], sol["new_gradient_banks"])
                    == (seed, 1, 365, "gpt-6.2-sol", "max", 0, 1, 0)
                    and sol["source_checkpoint_sha256"] == hashes["start_checkpoint"]
                    and sol["checkpoint_sha256"] == hashes["end_checkpoint"]
                    and sol["fit_receipt_sha256"] == hashes["end_fit"]
                    and sol["ordered_batch_sha256"] == hashes["ordered_batch_sha256"]
                    and sol["selection_sha256"] == hashes["selection"]
                    and sol["reveal_sha256"] == hashes["reveal"]
                    and sol["development"] == final["validation"], "Sol receipt binding")
        out["bindings"].append(hashes)
    for h in out["bindings"][-len(ARMS):]:
        h["bank"] = sels["N"]["files"][BANK]
    for arm in ("S", "Sol"):
        require(all(np.array_equal(x, y) for x, y in zip(start[arm][1:], start["N"][1:])),
                "Shared state arrays differ")
    return start, end, paths, sels, chosen


def batch_summary(seed, frame, start, paths, sels, chosen, out):
    _, labeled, pool, _, _ = start["N"]
    initial = frame.iloc[labeled]
    bank = np.load(digest(paths["N"] / BANK, sels["N"]["files"][BANK]), allow_pickle=False)
    require(bank.shape == (3330, 2, 512) and np.isfinite(bank).all(), "Invalid bank")
    factors = gradient_posterior_factors(bank[333:], bank[:333], prior_precision=1,
                                         observation_noise=np.eye(2))
    var = np.square(factors).sum(axis=(1, 2))
    pos = {row: i for i, row in enumerate(pool)}
    batches = {arm: [pos[i] for i in rows] for arm, rows in chosen.items()}
    evaluate = BatchEvaluator(bank, 333, sorted(set().union(*batches.values())))
    gains = {arm: evaluate(rows) for arm, rows in batches.items()}
    audit = sels["N"]["acquisition_contract"]["audit"]
    require(np.isclose(gains["N"], audit["initial_risk"] - audit["final_risk"], rtol=1e-7, atol=1e-9),
            "Current-U gain replay")
    selected = {arm: frame.iloc[rows] for arm, rows in chosen.items()}
    for arm in ARMS:
        data, ids = selected[arm], sels[arm]["outgoing_ids"]
        coverage, pairs = geometry_rows(dict(seed=seed, arm=arm), paths[arm], start[arm][0], frame, ids)
        model_pairs(frame, labeled, chosen[arm], pairs)
        out["pairs"].extend(pairs)
        fn = "selected_predictions.npy"
        pred = np.load(digest(paths[arm] / fn, sels[arm]["files"][fn]), allow_pickle=False)
        require(pred.shape == (32, 6) and np.isfinite(pred).all(), "Bad selected predictions")
        coverage.update(new_model_inputs=len(set(data.model_key) - set(initial.model_key)),
                        new_scaffolds=len(set(data.scaffold) - set(initial.scaffold)),
                        model_visible_strict_pairs=sum(p["input_distinct"] for p in pairs),
                        high_ivr_variance_fraction=(var[batches[arm]] >= np.quantile(var, .9)).mean(),
                        ivr_gain=gains[arm], ivr_fraction_of_N=gains[arm] / gains["N"],
                        PE_EA_5_1=data["PE/EA"].eq("5/1").sum(), PE_EA_10_1=data["PE/EA"].eq("10/1").sum(),
                        PE_EA_50_1=data["PE/EA"].eq("50/1").sum())
        for idx, e in enumerate(("V1", "V2")):
            coverage[f"{e}_median_q50_ml"] = np.median(pred[:, 3*idx+1])
            coverage[f"{e}_median_width_ml"] = np.median(pred[:, 3*idx+2] - pred[:, 3*idx])
        out["batches"].append(coverage)
    def same_ratio(g):
        return set(zip(g.canonical_smiles, g.EA_fraction))

    for a, b in combinations(ARMS, 2):
        left, right = selected[a], selected[b]
        common = set(left.canonical_smiles) & set(right.canonical_smiles)
        out["overlaps"].append(dict(seed=seed, arm=a, other=b, shared_rows=len(set(chosen[a]) & set(chosen[b])),
                                    shared_molecules=len(common), shared_new_molecules=len(common - set(initial.canonical_smiles)),
                                    shared_molecule_ratio_pairs=len(same_ratio(left) & same_ratio(right)),
                                    shared_model_inputs=len(set(left.model_key) & set(right.model_key))))
    return selected


def summarize(g, scales):
    values = dict(n=len(g), molecules=g.canonical_smiles.nunique(), tail_n=g.tail42.sum())
    for arm in ("initial", *ARMS):
        values[f"{arm}_sse"] = g[f"{arm}_normalized_sq_error"].sum()
        if arm != "initial":
            for key in ("mol", "ratio", "input"):
                values[f"{arm}_{key}_hits"] = g[f"{arm}_{key}"].sum()
    for a, b in DIFFS:
        diff = f"{a}_minus_{b}"
        d = g[f"{a}_normalized_sq_error"] - g[f"{b}_normalized_sq_error"]
        values[diff] = d.sum()
        values[diff + "_improved_rows"] = (d < 0).sum()
        for e in ("V1", "V2"):
            raw = g[f"{a}_{e}_sq_error_ml2"] - g[f"{b}_{e}_sq_error_ml2"]
            values[f"{diff}_{e}"] = raw.sum() / (2 * scales[e]**2)
    return values


def ratio_list(g):
    return "|".join(sorted(set(g["PE/EA"])))


def outcomes(seed, frame, split, anchor, start, end, selected, out):
    # First and only use of truth. base.errors restricts reveal to 416 validation rows.
    states = {"initial": start["N"], **end}
    dev = base.errors(frame, split, anchor, states)
    for arm, state in states.items():
        out["metrics"].append(dict(seed=seed, arm=arm, **state[0]["validation"]))
    dev["tail42"] = dev.initial_normalized_sq_error.rank(method="first", ascending=False) <= 42
    dev["in_L333"] = dev.canonical_smiles.isin(frame.iloc[start["N"][1]].canonical_smiles)
    for arm, batch in selected.items():
        for label, keys in (("mol", ["canonical_smiles"]), ("ratio", ["canonical_smiles", "EA_fraction"]),
                            ("input", ["model_key"])):
            dev[f"{arm}_{label}"] = pd.MultiIndex.from_frame(dev[keys]).isin(pd.MultiIndex.from_frame(batch[keys]))
    fixed = dev.tail42 & dev.S_mol & ~dev.N_mol
    strata = {"all": dev.index >= 0, "tail42": dev.tail42, "body374": ~dev.tail42,
              "fixed": fixed, "outside_fixed": ~fixed, "fixed_Sol_hit": fixed & dev.Sol_mol,
              "fixed_Sol_miss": fixed & ~dev.Sol_mol}
    for hit_a, hit_b, name in [(True, True, "both"), (True, False, "S"), (False, True, "Sol"), (False, False, "neither")]:
        mask = (dev.S_mol == hit_a) & (dev.Sol_mol == hit_b)
        strata[f"mol_{name}"] = mask
        strata[f"tail_mol_{name}"] = dev.tail42 & mask
    for ratio in sorted(dev["PE/EA"].unique()):
        strata[f"PE_EA_{ratio}"] = dev["PE/EA"].eq(ratio)
    scales = anchor["endpoint_scale_ml"]
    for name, mask in strata.items():
        out["development"].append(dict(seed=seed, group=name, **summarize(dev[mask], scales)))
    if seed not in (6101, 157):
        return
    for name in ("all", "fixed"):
        for molecule, g in dev[strata[name]].groupby("canonical_smiles"):
            row = dict(seed=seed, group=name, name=g["name"].iloc[0], in_L333=g.in_L333.iloc[0],
                       dev_PE_EA=ratio_list(g))
            for arm, batch in selected.items():
                matched = batch[batch.canonical_smiles == molecule]
                row[arm + "_selected_n"] = len(matched)
                row[arm + "_PE_EA"] = ratio_list(matched)
            out["molecules"].append(dict(**row, **summarize(g, scales)))


def main():
    require(os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU only")
    digest(Path(extract.__file__), "8e8d82f643710d6a079592a52cfafc822ba48f52ad21b6b634872dcfb1ee6d7c")
    out = defaultdict(list)
    frame = inputs()
    for seed in SEEDS:
        clock = perf_counter()
        split, anchor = base.split_and_anchor(seed)
        start, end, paths, sels, chosen = sealed(seed, split, anchor, out)
        selected = batch_summary(seed, frame, start, paths, sels, chosen, out)
        outcomes(seed, frame, split, anchor, start, end, selected, out)
        print(f"{seed} checked in {perf_counter()-clock:.2f}s", file=sys.stderr)
    data = {key: json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=15))
            for key, rows in out.items()}
    print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
