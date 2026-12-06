"""Summarize completed Task C receipts with seed-paired development metrics."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

from .task_c import ARMS, SEEDS, read


def response_index(record):
    return {(row["axis"], row["endpoint"]): row for row in record["condition_response"]}


def summarize(evidence, output):
    output.mkdir(parents=True, exist_ok=True)
    fits, qualifications = {}, {}
    for seed in SEEDS:
        path = evidence / "qualification" / f"seed_{seed}.json"
        if path.is_file():
            qualifications[seed] = read(path)
        for arm in ARMS:
            path = evidence / "fits" / str(seed) / arm / "complete.json"
            if path.is_file():
                fits[seed, arm] = read(path)
    score = "combined_normalized_rmse"
    pairs = {}
    data = []
    for seed in SEEDS:
        baseline = qualifications.get(seed, {}).get("L333_validation", {}).get(score)
        for arm in ARMS:
            row = {"seed": seed, "arm": arm, "L333_NRMSE": baseline, "L365_NRMSE": None,
                   "AULC333_365": None, "V1_RMSE_ml": None, "V2_RMSE_ml": None, "training_seconds": None}
            if fit := fits.get((seed, arm)):
                check = fit["validation"]
                endpoint = check[score]
                row.update(L365_NRMSE=endpoint, AULC333_365=(baseline + endpoint) / 2,
                           V1_RMSE_ml=check["V1_rmse"], V2_RMSE_ml=check["V2_rmse"],
                           training_seconds=fit["fit"]["training_seconds"])
            data.append(row)
    for right in ("A", "C"):
        by_seed = {}
        for seed in SEEDS:
            if (seed, "B") in fits and (seed, right) in fits:
                b = fits[seed, "B"]["validation"][score]
                other = fits[seed, right]["validation"][score]
                by_seed[seed] = {"B_minus_other_NRMSE": b - other, "relative_change": b / other - 1,
                                 "B_minus_other_AULC": (b - other) / 2}
        values = [v["B_minus_other_NRMSE"] for v in by_seed.values()]
        pairs[f"B_minus_{right}"] = {"paired_seeds": len(by_seed), "by_seed": by_seed,
                                      "improved": sum(v < 0 for v in values),
                                      "mean": mean(values) if values else None,
                                      "median": median(values) if values else None,
                                      "min": min(values) if values else None,
                                      "max": max(values) if values else None}
    response_by_axis = defaultdict(dict)
    response_rows = []
    for (seed, arm), fit in sorted(fits.items()):
        for row in fit["condition_response"]:
            response_rows.append({"seed": seed, "arm": arm, **row})
    for seed in SEEDS:
        if (seed, "A") not in fits or (seed, "B") not in fits:
            continue
        control = response_index(fits[seed, "A"])
        treatment = response_index(fits[seed, "B"])
        for key, row in control.items():
            if key[0] not in ("EA_fraction", "V/ul") or not row["strict_level_pairs"]:
                continue
            baseline = row["difference_mae_ml"]
            after = treatment[key]["difference_mae_ml"]
            response_by_axis["/".join(key)][seed] = {
                "pairs": row["strict_level_pairs"], "A_MAE_ml": baseline, "B_MAE_ml": after,
                "MAE_change_ml": after - baseline,
            }
    guardrails = {}
    for key, by_seed in response_by_axis.items():
        control = mean(v["A_MAE_ml"] for v in by_seed.values())
        treatment = mean(v["B_MAE_ml"] for v in by_seed.values())
        guardrails[key] = {"seed_count": len(by_seed), "relative_change": treatment / control - 1 if control else None,
                           "by_seed": by_seed}
    full = len(fits) == 15
    primary = pairs["B_minus_A"]
    base_nrmse = mean(fits[s, "A"]["validation"][score] for s in SEEDS) if full else None
    advance = {
        "mean_relative_improvement": -primary["mean"] / base_nrmse if full else None,
        "at_least_4_of_5_improved": primary["improved"] >= 4 if full else None,
        "worst_relative_worsening": max(v["relative_change"] for v in primary["by_seed"].values()) if full else None,
        "condition_relative_worsening_at_most_5pct": (
            all(v["relative_change"] <= 0.05 for v in guardrails.values() if v["relative_change"] is not None)
            if full and guardrails else None),
    }
    advance["passes"] = (full and advance["mean_relative_improvement"] >= 0.01
                         and advance["at_least_4_of_5_improved"] and advance["worst_relative_worsening"] <= 0.03
                         and advance["condition_relative_worsening_at_most_5pct"] is True)
    result = {
        "status": "COMPLETE" if full else "PARTIAL",
        "fits": len(fits), "expected_fits": 15, "new_API": 0, "new_gradient_banks": 0,
        "qualified_seeds": sorted(qualifications), "paired": pairs, "condition_guardrails": guardrails,
        "advance_criteria": advance,
        "mechanism": "B/C uses the shared strict EA axis, with a remaining latent-tail gain difference for seed 12203.",
        "qualification": qualifications,
    }
    (output / "task_c_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    for filename, table in (("task_c_curves.csv", data), ("task_c_condition_response.csv", response_rows)):
        if table:
            with (output / filename).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
    return data, pairs


def draw(data, pairs, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    figure, (scores, effects) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    colors = {"A": "#42516b", "B": "#007864", "C": "#a95e26"}
    names = {"A": "Gradient-IVR", "B": "LLM substitution", "C": "Matched deterministic substitution"}
    for arm in ARMS:
        rows = [row for row in data if row["arm"] == arm and row["L365_NRMSE"] is not None]
        for row in rows:
            scores.plot([333, 365], [row["L333_NRMSE"], row["L365_NRMSE"]],
                        color=colors[arm], alpha=0.26)
        if rows:
            scores.plot([333, 365], [mean(row["L333_NRMSE"] for row in rows),
                                    mean(row["L365_NRMSE"] for row in rows)],
                        marker="o", color=colors[arm], label=names[arm])
    scores.set(xlabel="Active labels", ylabel="Development combined NRMSE", xticks=[333, 365])
    if any(row["L365_NRMSE"] is not None for row in data):
        scores.legend(frameon=False, fontsize=8, title="Pale lines show individual seeds")
    width = 0.36
    pair_legend = []
    for index, right in enumerate(("A", "C")):
        rows = pairs[f"B_minus_{right}"]["by_seed"]
        for seed, row in rows.items():
            effects.bar(SEEDS.index(seed) + (index - 0.5) * width, row["B_minus_other_NRMSE"], width,
                        color=colors[right])
        if rows:
            pair_legend.append(Patch(facecolor=colors[right], label=f"B minus {right}"))
    effects.axhline(0, lw=0.8, color="#717781")
    effects.set(xlabel="Seed", ylabel="Paired NRMSE change at L365", xticks=range(len(SEEDS)), xticklabels=SEEDS)
    if pair_legend:
        effects.legend(handles=pair_legend, frameon=False)
    figure.savefig(output / "task_c_mechanism.png", dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    data, pairs = summarize(args.evidence, args.output)
    if args.plot:
        draw(data, pairs, args.output)
