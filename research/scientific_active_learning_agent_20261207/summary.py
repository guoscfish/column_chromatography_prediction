"""Summarize sealed development receipts and paired normalized trapezoidal AULC."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

SEEDS = (157, 887, 2357, 6101, 12203)
METHODS = ("P0", "P1", "N0", "N1", "H1", "H2", "A1")
PAIRS = (("P1", "P0"), ("N1", "N0"), ("H1", "P1"), ("H1", "H2"), ("H1", "N0"),
         ("H2", "N0"), ("A1", "H1"), ("A1", "N1"))


def read(path):
    return json.loads(path.read_bytes())


def _load_current(root, target):
    records = []
    for seed in SEEDS:
        for method in METHODS:
            patterns = [root / "trajectories" / f"{method}-{seed}"]
            if method == "A1":
                patterns += [root / "trajectories" / f"A1-adaptive-scientific-v1-{seed}"]
            for node_root in patterns:
                for path in sorted(node_root.glob("round_*/fit_receipt.json")):
                    receipt = read(path)
                    if receipt["active_labels"] > target:
                        continue
                    if (receipt["seed"] != seed or receipt["test_truth_access_count"] != 0
                            or not receipt["validation"]["all_outputs_finite"]):
                        raise ValueError(f"invalid fit receipt {path}")
                    records.append({"method": method, "seed": seed, "budget": receipt["active_labels"],
                                    **{field: receipt["validation"][field] for field in
                                       ("combined_normalized_rmse", "V1_rmse", "V2_rmse")},
                                    "checkpoint_sha256": receipt["fit"]["checkpoint_sha256"],
                                    "provenance": "current", "receipt": str(path)})
    return records


def _load_historical(path, target, *, arms):
    rows = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            arm = row.get("arm") or row["method"]
            budget = int(row.get("budget", row.get("active_labels")))
            if arm in arms and budget <= target:
                rows.append({"method": arms[arm], "seed": int(row["seed"]), "budget": budget,
                             **{field: float(row[field]) for field in ("combined_normalized_rmse", "V1_rmse", "V2_rmse")},
                             "checkpoint_sha256": row["checkpoint_sha256"], "provenance": "archived",
                             "receipt": str(path)})
    return rows


def _area(points, target):
    values = [points[budget]["combined_normalized_rmse"] for budget in range(333, target + 1, 32)]
    return fmean((left + right) / 2 for left, right in zip(values, values[1:]))


def aggregate(records, target, *, qualified_p0=False):
    grouped = {}
    for row in records:
        key = (row["method"], row["provenance"], row["seed"])
        points = grouped.setdefault(key, {})
        if row["budget"] in points:
            raise ValueError(f"duplicate {key} budget {row['budget']}")
        points[row["budget"]] = row
    full = set(range(333, target + 1, 32))
    cells = {(method, label, seed): {"fits_through_window": len(points) - int(333 in points),
                                    "max_budget": max(points), "aulc": _area(points, target) if full <= points.keys() else None,
                                    "endpoint": points.get(target, {}).get("combined_normalized_rmse")}
             for (method, label, seed), points in grouped.items()}
    pairs = {}
    for left, right in PAIRS:
        effects = []
        for seed in SEEDS:
            left_key = (left, "current", seed)
            right_key = (right, "current", seed)
            if right == "P0" and qualified_p0 and right_key not in cells:
                right_key = ("P0", "archived", seed)
            if left_key not in cells or right_key not in cells:
                continue
            a, b = cells[left_key], cells[right_key]
            if a["aulc"] is None or b["aulc"] is None:
                continue
            if grouped[left_key][333]["checkpoint_sha256"] != grouped[right_key][333]["checkpoint_sha256"]:
                raise ValueError(f"{left}/{right} seed {seed} does not start from a shared L333 state")
            effects.append({"seed": seed, "aulc_delta": a["aulc"] - b["aulc"], "endpoint_delta": a["endpoint"] - b["endpoint"]})
        pairs[f"{left}_vs_{right}"] = effects
    return {"target": target, "seed_denominator": len(SEEDS), "p0_parity_pass": qualified_p0,
            "curves": [dict(method=m, provenance=p, seed=s, **value) for (m, p, s), value in sorted(cells.items())],
            "paired": pairs, "test_truth_access_count": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--target", type=int, choices=range(365, 814, 32), default=653)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive = args.repo / "research/llm_numerical_revision_stagewise_20261206/results/a/five_seed_with_supplemental_2357/a_per_round.csv"
    rows = _load_current(args.run, args.target)
    rows += _load_historical(archive, args.target, arms={"pure": "P0", "historical_current_ivr": "N0"})
    parity = args.run / "hardware" / "hardware_parity.json"
    proof = read(parity) if parity.is_file() else {}
    qualified = (proof.get("status") == "PASS" and proof.get("seeds") == list(SEEDS)
                 and proof.get("passed_seeds") == list(SEEDS) and proof.get("test_truth_access_count") == 0
                 and args.target <= 653)
    result = aggregate(rows, args.target, qualified_p0=qualified)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "summary.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    with (args.output / "per_round.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    main()
