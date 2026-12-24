#!/usr/bin/env python3
"""Reproduce the 2026-12-16 retrospective 4 g decision audit, with Python 3.9+.

Usage
    python3 -B audit_elution_choices.py /path/to/column_chromatography_prediction

No model fitting or network access. Emits JSON to stdout. Uses only the 3 legacy
compound-validation predictions for endpoint analysis. The active learning
manifests are used for input support counts only. No test outcomes are scored.
A paired comparison of single-solute windows cannot measure mixture separation.
"""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

SEEDS = (42, 525, 1101)
AL_SEEDS = (157, 887, 2357, 6101, 12203)
GRID = tuple(f"{i}/1" for i in (0, 1, 2, 5, 10, 20, 50))
SMALL, LARGE = "20/1", "50/1"
CONTEXT = ("column_specs", "Flow mL/min", "loading solvent",
           "Volume of loading solvent/ul", "V/ul")
QUAL = Path("studies/predictor/final_4g_qualification")
AL = Path("studies/active_learning/qgeognn_v2_row_sequential_b32/splits")
COLUMNS = ("V1_true", "V2_true", "V1_q50", "V2_q50")


def csv_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def colmean(rows):
    rows = list(rows)
    if not rows:
        raise ValueError("A comparison has no support")
    assert all(row.keys() == rows[0].keys() for row in rows)
    return {key: mean(r[key] for r in rows) for key in rows[0]}


def windows(x, y):
    a, b = x
    c, d = y
    distance = abs((a+b-c-d)/2)
    width = (b-a+d-c)/2
    gap = max(c-b, a-d)
    assert math.isclose(distance-width, gap, abs_tol=1e-7)
    return dict(distance=distance, half_width_sum=width, gap=gap,
                volume=max(b, d))


def match_inputs(ids, meta):
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for sid in ids:
        mol, context, ratio, _, _ = meta[sid]
        grouped[context][mol][ratio].append(sid)
    return grouped


def support(ids, meta):
    pairs = {2: set(), 3: set()}
    for mols in match_inputs(ids, meta).values():
        for a, b in itertools.combinations(sorted(mols), 2):
            n = len(mols[a].keys() & mols[b].keys())
            for k in pairs:
                if n >= k:
                    pairs[k].add((a, b))
    return dict(n_rows=len(ids), at_least_two_ratios=len(pairs[2]),
                at_least_three_ratios=len(pairs[3]))


def read_validation(root, seed, meta):
    rows = list(csv_rows(root/QUAL/"splits"/f"compound_seed_{seed}.csv"))
    check = {r["sample_id"]: r for r in rows}
    assert len(rows) == len(check) == len(meta)
    for sid, r in check.items():
        assert (meta[sid][0], meta[sid][-1]) == (r["canonical_smiles"], int(r["source_row"]))
    ids = {r["sample_id"] for r in rows if r["split"] == "validation"}
    train = {r["canonical_smiles"] for r in rows if r["split"] == "train"}
    assert not train & {meta[sid][0] for sid in ids}
    path = root/QUAL/"results"/"compound"/f"seed_{seed}"/"predictions.csv.gz"
    pred = {}
    for row in csv_rows(path):
        if row["split"] != "validation":
            continue
        sid = row["sample_id"]
        assert sid in ids and sid not in pred
        t = tuple(float(row[k]) for k in COLUMNS)
        assert all(map(math.isfinite, t)) and 0 <= t[2] <= t[3]
        pred[sid] = t
    assert ids == pred.keys()
    return pred


def full_cases(pred, meta, grid, strict=True):
    """One context must supply the entire menu for each compound separately."""
    groups = match_inputs(pred, meta)
    for context, mols in sorted(groups.items()):
        eligible = {}
        for mol, by_ratio in sorted(mols.items()):
            if not set(grid) <= by_ratio.keys():
                continue
            ids = [sid for r in grid for sid in by_ratio[r]]
            if any(not (0 <= pred[s][0] <= pred[s][1]) for s in ids):
                continue
            if strict and (len(ids) != len(grid) or len({meta[s][3] for s in ids}) != 1):
                continue
            eligible[mol] = {
                r: tuple(mean(t) for t in zip(*(pred[i] for i in by_ratio[r])))
                for r in grid
            }
        for a, b in itertools.combinations(sorted(eligible), 2):
            truth, forecast = {}, {}
            for r in grid:
                x, y = eligible[a][r], eligible[b][r]
                truth[r], forecast[r] = windows(x[:2], y[:2]), windows(x[2:], y[2:])
            yield (a, b), context, truth, forecast


def evaluate(cases, grid, threshold=0.0):
    per_pair = defaultdict(list)
    for pair, context, obs, pred in cases:
        # No observation used in either the q50 choice or the fallback choice.
        pick = max(grid, key=lambda x: pred[x]["gap"])
        check = SMALL if pred[SMALL]["gap"] > threshold else LARGE
        ok = {r: int(obs[r]["gap"] > threshold) for r in grid}
        s, l = ok[SMALL], ok[LARGE]
        center_up = obs[LARGE]["distance"] > obs[SMALL]["distance"]
        net_up = obs[LARGE]["gap"] > obs[SMALL]["gap"]
        d = {
            "best_observed_rate": max(ok.values()),
            "both": s*l, "only20": s*(1-l), "only50": (1-s)*l,
            "neither": (1-s)*(1-l), "center_up": int(center_up),
            "center_up_gap_not_up": int(center_up and not net_up),
            "width_term_up": int(obs[LARGE]["half_width_sum"] > obs[SMALL]["half_width_sum"]),
            "fallback_share_50": int(check == LARGE),
            "uniform_rate": mean(ok.values()),
            "uniform_ml": mean(obs[k]["volume"] for k in grid),
        }
        for key, r in [(f"fixed_{k.split('/')[0]}", k) for k in grid] + [
                ("max_pred_gap", pick), ("fallback", check)]:
            d[key+"_rate"] = ok[r]
            d[key+"_ml"] = obs[r]["volume"]
        per_pair[pair].append(d)
    avg = colmean(colmean(rows) for rows in per_pair.values())
    # Random routing with the same expected share of the two ratios in the split.
    p = avg["fallback_share_50"]
    for metric in ("ml", "rate"):
        avg["same_share_random_"+metric] = ((1-p)*avg["fixed_20_"+metric]
                                           + p*avg["fixed_50_"+metric])
    assert math.isclose(sum(avg[k] for k in ("only20", "only50", "both", "neither")), 1)
    assert math.isclose(avg["only50"] + avg["both"], avg["fixed_50_rate"])
    return dict(pairs=len(per_pair), molecules=len({i for p in per_pair for i in p}),
                contexts=sum(len(v) for v in per_pair.values()), estimates=avg)


def run(root):
    raw = {i: (tuple(r[k] for k in CONTEXT), r["PE/EA"],
               (r["CAS"], r["Density g/ml"], r["Purity"]))
           for i, r in enumerate(csv_rows(root/"dataset/dataset_4g.csv"), 2)}
    meta = {}
    for r in csv_rows(root/QUAL/"splits/compound_seed_42.csv"):
        line = int(r["source_row"])
        meta[r["sample_id"]] = (r["canonical_smiles"], *raw[line], line)
    assert len(meta) == 4163
    support_table = {}
    for seed in AL_SEEDS:
        ids = [r["sample_id"] for r in csv_rows(root/AL/f"row_seed_{seed}.csv")
               if r["role"] == "validation"]
        assert len(ids) == 416 and len(set(ids)) == len(ids)
        support_table[seed] = support(ids, meta)
    panel = {s: read_validation(root, s, meta) for s in SEEDS}
    out = dict(active_learning_input_support=support_table,
               validation_rows={s: len(panel[s]) for s in SEEDS},
               reversed_or_negative={s: sum(not (0 <= t[0] <= t[1])
                                  for t in panel[s].values()) for s in SEEDS})
    for name, grid, margin, strict in [
            ("main", GRID, 0, True), ("plus1ml", GRID, 1, True),
            ("plus2ml", GRID, 2, True), ("two_ratios", [SMALL, LARGE], 0, True),
            ("allow_replicate_means", GRID, 0, False)]:
        splits = {s: evaluate(full_cases(panel[s], meta, grid, strict), grid, margin)
                  for s in SEEDS}
        out[name] = dict(by_split=splits, mean=colmean(r["estimates"] for r in splits.values()))
    # Post hoc illustration. This example is not a new validation set.
    selected = {meta[s][-1]: list(x) for s, x in panel[42].items()
                if meta[s][-1] in (2973, 2976, 3604, 3607)}
    out["example_seed_42_source_rows"] = selected
    assert len(selected) == 4
    files = [Path("dataset/dataset_4g.csv")]
    for s in SEEDS:
        files.extend([QUAL/"splits"/f"compound_seed_{s}.csv",
                      QUAL/"results"/"compound"/f"seed_{s}"/"predictions.csv.gz"])
    files.extend(AL/f"row_seed_{s}.csv" for s in AL_SEEDS)
    out["input_sha256"] = {str(f): hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repository", nargs="?", type=Path, default=Path.cwd())
    print(json.dumps(run(cli.parse_args().repository.resolve()), indent=2, ensure_ascii=False))

