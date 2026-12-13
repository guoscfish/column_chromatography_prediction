"""Verify paired archives and derive Sol first-step interactions, offline."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
SOL = HERE.parent / "sol"
OLD = HERE.parents[1] / "scientific_ivr_complementarity_20261212"
sys.path.insert(0, str(OLD))
from revision_analysis import METRIC, SEEDS, check, read, sha, matched_state

CONTRASTS = ["DSol_minus_Sol", "DSol_minus_N", "DSol_minus_DS", "interaction",
             "DS_minus_S", "Sol_minus_N", "Sol_minus_S"]
METRICS = (METRIC, "V1_rmse", "V2_rmse", "V1_r2", "V2_r2")
COSTS = ("new_fits", "training_seconds", "fit_wall_seconds", "diagnostic_wall_seconds",
         "new_gradient_banks", "api_requests", "test_truth_access_count")


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired(x):
    result = {}
    for key in CONTRASTS:
        if key == "interaction":
            continue
        a, b = key.split("_minus_")
        result[key] = x[a] - x[b] if x[a] is not None else None
    result["interaction"] = None if x["DSol"] is None else result["DSol_minus_Sol"] - result["DS_minus_S"]
    if x["DSol"] is not None:
        check(math.isclose(result["interaction"], result["DSol_minus_DS"] - result["Sol_minus_S"], abs_tol=1e-12),
              "paired interaction mismatch")
    return result


def summary(deltas):
    rows = []
    for omit in (None, *SEEDS):
        for key in CONTRASTS:
            sample = [(r["seed"], r[key]) for r in deltas if r["seed"] != omit and r[key] is not None]
            values = [v for _, v in sample]
            record = dict(contrast=key, omitted_seed=omit, planned=5-int(omit is not None), n=len(values))
            if values:
                record.update(mean=mean(values), median=median(values), improved=sum(v<0 for v in values),
                              tied=sum(v==0 for v in values), worst_delta=max(values),
                              worst_seed=max(sample, key=lambda pair: pair[1])[0],
                              worst_degradation=max(0, max(values)))
            rows.append(record)
    return rows


def local(seed, old, locked, bindings, batches):
    legacy = matched_state(seed, 333, old)
    path = SOL / f"receipts/seed_{seed}_L365.json"
    sol = read(path)
    prefix = HERE / "evidence"
    d = read(prefix / f"seed_{seed}_decision.json")
    smoke = read(prefix / f"seed_{seed}_smoke.json")
    src = d["source"]
    check(sha(HERE / "CONTRACT.md") == locked["contract"]
          and (seed, 333) == (d["seed"], d["budget"])
          and smoke["status"] == "PASS" and smoke["seed"] == seed
          and src["inputs_sha256"] == sha(HERE / "inputs.json") == smoke["inputs_sha256"]
          and smoke["code_sha256"] == sha(HERE / "study.py")
          and src["replay_code_sha256"] == sha(HERE / "sol_replay.py") == smoke["replay_sha256"]
          and smoke["decision_sha256"] == d["decision_sha256"]
          and src["original_D_sha256"] == locked["original_D"][str(seed)] == legacy["D_decision_sha256"]
          and src["sol_L365_sha256"] == sha(path) == locked["sol"][str(seed)]
          and src["accepted_sha256"] == sol["accepted_sha256"]
          and src["scientific_selection_sha256"] == sol["selection_sha256"]
          and src["start_fit_sha256"] == bindings[seed, "Sol"]["start_fit"]
          and src["start_checkpoint_sha256"] == sol["source_checkpoint_sha256"] == legacy["S_origin_checkpoint_sha256"]
          and src["ordered_L_sha256"] == old["S"][0]["labeled_ids_hash"]
          and src["ordered_U_sha256"] == old["S"][0]["pool_ids_hash"]
          and src["bank_sha256"] == bindings[seed, "N"]["bank"]
          and src["numeric_selection_sha256"] == bindings[seed, "N"]["selection"]
          and sol["ordered_batch_sha256"] == bindings[seed, "Sol"]["ordered_batch_sha256"]
          and sol["fit_receipt_sha256"] == bindings[seed, "Sol"]["end_fit"]
          and 0 <= d["swaps"] <= 8 and d["no_swap"] == (d["swaps"]==0)
          and d["gain_after"] >= d["gain_before"]
          and abs(d["gain_N"] - legacy["proxy_N"]) < 1e-10
          and abs(d["gain_before"] - float(batches[seed, "Sol"]["ivr_gain"])) < 1e-10
          and all(d[k] == 0 for k in COSTS[-3:]), f"{seed} decision, bank or source mismatch")
    metrics = {"S": old["S"][1], "Sol": sol["development"], "N": old["N"][1],
               "DS": old["D333"][-1], "DSol": None}
    proxy = dict(S=legacy["proxy_S"], Sol=d["gain_before"], N=d["gain_N"],
                 DS=legacy["proxy_D"], DSol=d["gain_after"])
    cost = dict(seed=seed, decision_sha256=d["decision_sha256"], status="missing")
    rp, vp = (prefix / f"seed_{seed}_{name}.json" for name in ("result","verify"))
    if rp.exists() and vp.exists():
        r, v = read(rp), read(vp)
        check(v["result_sha256"] == sha(rp) and v["status"] == "PASS" and v["seed"] == seed == r["seed"]
              and (r["budget"], r["target"]) == (333,365)
              and v["decision_sha256"] == r["decision_sha256"] == d["decision_sha256"]
              and v["ordered_batch_sha256"] == d["ordered_batch_sha256"]
              and v["code_sha256"] == smoke["code_sha256"]
              and r["fit_receipt_sha256"] == v["fit_receipt_sha256"]
              and r["checkpoint_sha256"] == v["checkpoint_sha256"]
              and r["new_fits"] == int(not d["no_swap"])
              and (not r["new_fits"] or (r["bridge_sha256"] == sol["bridge_sha256"] == smoke["bridge_sha256"]
                  and r["physical_gpu_uuid"] == sol["physical_gpu_uuid"]))
              and all(r[k] == 0 for k in COSTS[-3:]) and r["metrics"]["all_outputs_finite"],
              f"{seed} result or verification mismatch")
        metrics["DSol"] = r["metrics"]
        cost.update(status="fit" if r["new_fits"] else "reuse", result_sha256=sha(rp),
                    physical_gpu_uuid=r["physical_gpu_uuid"], **{k:r[k] for k in COSTS})
    elif rp.exists() or vp.exists():
        raise ValueError(f"Incomplete result/verification pair for {seed}")
    rows = []
    for arm, m in metrics.items():
        row = dict(seed=seed, arm=arm, start=333, target=365, proxy=proxy[arm], proxy_over_N=proxy[arm]/proxy["N"])
        if m:
            check(all(math.isfinite(m[k]) for k in METRICS), f"{seed} invalid development score")
            row.update(**{k:m[k] for k in METRICS}, actual_gain=legacy["start_nrmse"] - m[METRIC])
        rows.append(row)
    scores = {a:(m[METRIC] if m else None) for a,m in metrics.items()}
    delta = paired(scores)
    row = dict(seed=seed, status=cost["status"], **scores, **delta,
               better_than_both=None if scores["DSol"] is None else int(scores["DSol"]<min(scores["Sol"],scores["N"])),
               replacements=d["swaps"], dependencies=d["dependencies"], trials=d["trials"],
               overlap_before=d["overlap_with_N"], overlap_after=d["final_overlap_with_N"],
               Sol_proxy_gain=proxy["DSol"]-proxy["Sol"], S_proxy_gain=proxy["DS"]-proxy["S"],
               Sol_revision_gain=None if scores["DSol"] is None else -delta["DSol_minus_Sol"],
               S_revision_gain=-delta["DS_minus_S"])
    return rows, row, cost


def main():
    def index(name):
        with (SOL / "first_round" / f"{name}.csv").open() as f:
            return {(int(r["seed"]), r["arm"]):r for r in csv.DictReader(f)}

    lock = read(HERE / "inputs.json")
    old = read(OLD / "evidence/archives.json")
    bindings, batches = index("bindings"), index("batches")
    metrics, deltas, costs = [], [], []
    for n in SEEDS:
        rows, row, cost = local(n, old[str(n)], lock, bindings, batches)
        metrics.extend(rows)
        deltas.append(row)
        costs.append(cost)
    totals = dict(planned=5, verified=sum(x["status"]!="missing" for x in costs),
                  **{k:sum(row.get(k,0) for row in costs) for k in COSTS})
    totals["fit_wall_gpu_hours"] = totals["fit_wall_seconds"] / 3600
    check(totals["new_fits"] <= 5, "quota exceeded")
    table(HERE / "metrics.csv", metrics)
    table(HERE / "paired.csv", deltas)
    table(HERE / "summary.csv", summary(deltas))
    table(HERE / "cost.csv", costs)
    (HERE / "cost.json").write_text(json.dumps(totals, sort_keys=True, indent=2)+"\n")
    print(json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()
