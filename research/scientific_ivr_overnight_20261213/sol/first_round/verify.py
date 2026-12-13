"""Validate against the frozen two-arm aggregates and Sol receipts before saving."""
import argparse
import csv
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[2] / "scientific_ivr_complementarity_20261212/mechanism/aggregates"
SEEDS = (157, 887, 2357, 6101, 12203)
ARMS = ("S", "Sol", "N")
FILES = {"bindings", "pairs", "batches", "overlaps", "metrics", "development", "molecules"}


def load(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(test, msg):
    if not test:
        raise ValueError(msg)


def index(rows, *keys):
    result = {tuple(str(r[k]) for k in keys): r for r in rows}
    check(len(result) == len(rows), f"duplicate keys: {keys}")
    return result


def near(a, b, key):
    check(isclose(float(a), float(b), abs_tol=1e-8, rel_tol=1e-6), f"{key}: {a} != {b}")


def validate(data):
    check(set(data) == FILES, "unexpected data")
    for name, rows in data.items():
        check(rows and not set(rows[0]).intersection({"sample_id", "canonical_smiles", "id", "truth", "outgoing_ids"}),
              f"empty file or private field in {name}")
    for name in ("bindings", "metrics", "batches", "pairs"):
        keys = ["seed", "arm"] + (["axis"] if name == "pairs" else [])
        entries = index(data[name], *keys)
        expected = index(load(OLD / f"{name}.csv"), *keys)
        for key, current in entries.items():
            if key[1] == "Sol":
                continue
            previous = expected[key]
            for k in current.keys() & previous.keys():
                if name == "bindings" or k in (*keys, "all_outputs_finite"):
                    check(str(current[k]) == previous[k], f"{key} differs in {k}")
                else:
                    near(current[k], previous[k], f"{name}/{key}/{k}")
        check(set(entries) == set(expected) | {(k[0], "Sol", *k[2:]) for k in expected}, f"incomplete {name}")

    bindings = index(data["bindings"], "seed", "arm")
    metrics = index(data["metrics"], "seed", "arm")
    dev = index(data["development"], "seed", "group")
    overlaps = index(data["overlaps"], "seed", "arm", "other")
    prior = {r["seed"]: r for r in load(OLD / "development.csv") if r["before"] == "N" and r["after"] == "S"
             and r["axis"] == "initial_tail_by_coverage" and r["group"] == "tail_S"}
    for n in SEEDS:
        seed = str(n)
        receipt = json.loads((HERE.parent / f"receipts/seed_{n}_L365.json").read_text())
        sol = bindings[seed, "Sol"]
        for k, src in {"start_checkpoint": "source_checkpoint_sha256", "end_checkpoint": "checkpoint_sha256",
                       "ordered_batch_sha256": "ordered_batch_sha256", "end_fit": "fit_receipt_sha256",
                       "selection": "selection_sha256", "reveal": "reveal_sha256"}.items():
            check(sol[k] == receipt[src], f"{n}: Sol {k}")
        for a in ARMS:
            check(bindings[seed, a]["start_checkpoint"] == sol["start_checkpoint"]
                  and bindings[seed, a]["bank"] == sol["bank"], "shared state/bank mismatch")
        for a, b in (("S", "Sol"), ("S", "N"), ("Sol", "N")):
            pair = overlaps[seed, a, b]
            check(0 <= int(pair["shared_rows"]) <= 32 and int(pair["shared_new_molecules"]) <=
                  int(pair["shared_molecules"]) <= 32, "overlap out of range")
        all_rows, fixed = dev[seed, "all"], dev[seed, "fixed"]
        check(int(all_rows["n"]) == 416 and int(dev[seed, "tail42"]["n"]) == 42, "wrong development size")
        check(int(fixed["n"]) == int(prior[seed]["n"]), "old stratum size mismatch")
        for arm in ("initial", "N", "S"):
            near(fixed[arm + "_sse"], prior[seed][arm + "_normalized_sse"], "old stratum SSE")
        for arm in ("initial", *ARMS):
            score = metrics[seed, arm]["combined_normalized_rmse"]
            if arm == "Sol":
                near(score, receipt["development"]["combined_normalized_rmse"], "Sol metric")
            near(sqrt(float(all_rows[arm + "_sse"]) / 416), score, "score reconstruction")
        for (s, _), row in dev.items():
            if s != seed:
                continue
            for a, b in (("Sol", "N"), ("Sol", "S"), ("N", "S")):
                diff = a + "_minus_" + b
                near(float(row[a+"_sse"]) - float(row[b+"_sse"]), row[diff], "contrast")
                near(float(row[diff+"_V1"]) + float(row[diff+"_V2"]), row[diff], "endpoint sum")
        for group, pieces in (("all", ["tail42", "body374"]), ("all", ["fixed", "outside_fixed"]),
                              ("fixed", ["fixed_Sol_hit", "fixed_Sol_miss"]),
                              ("all", ["mol_both", "mol_S", "mol_Sol", "mol_neither"]),
                              ("all", [g for s, g in dev if s == seed and g.startswith("PE_EA_")]),
                              ("all", None), ("fixed", None)):
            if pieces is None and n not in (6101, 157):
                continue
            parts = ([dev[seed, p] for p in pieces] if pieces else
                     [r for r in data["molecules"] if str(r["seed"]) == seed and r["group"] == group])
            for k in ("n", "tail_n", "S_sse", "Sol_sse", "N_sse", "initial_sse", "Sol_minus_N", "Sol_minus_S"):
                near(sum(float(p[k]) for p in parts), dev[seed, group][k], f"{n} partition {group}/{k}")
        print(f"{n}: controls/bindings, B32, scores, endpoint and subgroup sums OK; "
              f"old tail stratum {fixed['n']} rows; Sol covers {fixed['Sol_mol_hits']}")


def summary(rows):
    metrics = index(rows, "seed", "arm")
    paired = []
    for a, b in (("Sol", "S"), ("Sol", "N"), ("S", "N")):
        def score(seed, arm):
            return float(metrics[str(seed), arm]["combined_normalized_rmse"])

        for omitted in (None, *SEEDS):
            diff = [score(n, a) - score(n, b) for n in SEEDS if n != omitted]
            paired.append(dict(arm=a, control=b, omitted=omitted or "none", n=len(diff),
                               mean_delta=mean(diff), median_delta=median(diff),
                               improved=sum(x < 0 for x in diff), worst_delta=max(diff)))
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receive", action="store_true", help="validate JSON from stdin and write CSV")
    args = parser.parse_args()
    data = json.load(sys.stdin) if args.receive else {k: load(HERE / f"{k}.csv") for k in FILES}
    validate(data)
    stats = summary(data["metrics"])
    if args.receive:
        data["summary"] = stats
        for name, rows in data.items():
            with (HERE / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    else:
        reference = load(HERE / "summary.csv")
        check(len(reference) == len(stats), "incomplete summary")
        for current, stored in zip(stats, reference):
            for key, value in current.items():
                if isinstance(value, float):
                    near(value, stored[key], "summary")
                else:
                    check(str(value) == stored[key], "summary")
        print("Three five-seed contrasts and 15 leave-one-out summaries OK")


if __name__ == "__main__":
    main()
