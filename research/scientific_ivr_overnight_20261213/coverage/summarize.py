"""Create paired results and leave-one-seed-out diagnostics from the CPU audit."""
from pathlib import Path
import csv
from hashlib import sha256
from itertools import product
import json
from statistics import mean, median

HERE = Path(__file__).resolve().parent
SEEDS = (157,887,2357,6101,12203)
ARMS = ("S", "N", "Sprime", "Nprime")
METRIC = "combined_normalized_rmse"
SUMMARY = [METRIC, "V1_rmse", "V2_rmse", "V1_r2", "V2_r2"]
DIFF = ("S_minus_N", "Sprime_minus_Nprime", "Sprime_minus_S", "Nprime_minus_N", "difference_in_differences")


def write(name, records):
    with (HERE/f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def stats(scores, higher=False):
    by_benefit = {s: v if higher else -v for s,v in scores.items()}
    worst = min(scores, key=by_benefit.get)
    return dict(n=len(scores), mean=mean(scores.values()), median=median(scores.values()),
                directional_wins=sum(v>0 for v in by_benefit.values()), worst_seed=worst,
                worst_delta=scores[worst], worst_degradation=max(0,-by_benefit[worst]))


def interval(x):
    # All 5^5 paired draws. Descriptive only, not an independent validation interval.
    grid = sorted(mean(p) for p in product(x, repeat=len(x)))
    def q(prob):
        loc = (len(grid)-1)*prob
        return grid[int(loc)] + (loc-int(loc))*(grid[int(loc)+1]-grid[int(loc)])
    return q(.025),q(.975)


def paired(values):
    old = values["S"]-values["N"]
    changed = values["Sprime"]-values["Nprime"]
    return dict(zip(DIFF,(old,changed,values["Sprime"]-values["S"],values["Nprime"]-values["N"],changed-old)))


def main():
    report = json.loads((HERE/"verified.json").read_bytes())
    with (HERE/"replay.csv").open() as stream:
        seals = {(int(r["seed"]),r["arm"]):r for r in csv.DictReader(stream)}
    assert report["status"] == "PASS" and report["source"]["manifest_sha256"] == sha256((HERE/"replay.csv").read_bytes()).hexdigest()
    records = {row["seed"]:row for row in report["results"]}
    assert tuple(records)==SEEDS and len(report["results"])==5
    metrics, regions, cost = [], [], []
    for seed,item in records.items():
        for group in item["development"]:
            regions.append({k:group[k] for k in ("seed","group","n","initial",*ARMS)} |
                           {k:v for k,v in group.items() if k not in ("seed","group","n","initial",*ARMS)})
        for arm in (*ARMS,"initial"):
            row = item["metrics"][arm]
            assert row["all_outputs_finite"]
            metrics.append(dict(seed=seed, arm=arm, budget=333 if arm=="initial" else 365, **row))
        for arm in ("Sprime","Nprime"):
            receipt = item["receipts"][arm]
            assert receipt["decision_sha256"]==seals[seed,arm[0]]["decision_sha256"]
            assert receipt["metrics"]==item["metrics"][arm]
            cost.append(dict(seed=seed, arm=arm, **{key:receipt[key] for key in
                ("fit_seconds","training_seconds","diagnostic_seconds","anchor_seconds","selection_seconds",
                 "new_gradient_banks","test_truth_access_count","api_requests","decision_sha256","fit_sha256","checkpoint")}))
    write("metrics", metrics)
    write("development", regions)
    write("cost",cost)
    pairs, summary, sensitivity, arms = [], [], [], []
    for metric in SUMMARY:
        deltas = {}
        for seed in SEEDS:
            values = {arm:records[seed]["metrics"][arm][metric] for arm in ARMS}
            deltas[seed] = paired(values)
            pairs.append(dict(metric=metric,seed=seed,**values,**deltas[seed]))
        for arm in ARMS:
            values = [records[s]["metrics"][arm][metric] for s in SEEDS]
            arms.append(dict(metric=metric,arm=arm,mean=mean(values),median=median(values)))
        for contrast in DIFF:
            scores = {s:deltas[s][contrast] for s in SEEDS}
            pref = dict(metric=metric, contrast=contrast)
            high = metric.endswith("_r2")
            lo,hi = interval(list(scores.values()))
            summary.append(dict(**pref,**stats(scores,high),bootstrap_lo=lo,bootstrap_hi=hi))
            for omit in SEEDS:
                sub = {k:v for k,v in scores.items() if k!=omit}
                sensitivity.append(dict(**pref, omit=omit, **stats(sub,high)))
    write("paired",pairs)
    write("arm_summary",arms)
    write("contrasts",summary)
    write("leave_one_out",sensitivity)
    log = (HERE/"train_01.log").read_text().splitlines()
    lease, = [float(line.split()[1]) for line in log if line.startswith("LEASE_SECONDS")]
    ledger = dict(fits=len(cost), new_gradient_banks=0, api_requests=0, physical_gpu_uuid=report["source"]["gpu"],
                  GPU_lease_seconds=lease, GPU_lease_hours=lease/3600, **{
                       k:sum(r[k] for r in cost) for k in
                       ("fit_seconds","training_seconds","diagnostic_seconds","anchor_seconds","selection_seconds")})
    print(json.dumps(ledger,indent=2))
    (HERE/"cost.json").write_text(json.dumps(ledger,indent=2)+"\n")


if __name__=="__main__":
    main()
