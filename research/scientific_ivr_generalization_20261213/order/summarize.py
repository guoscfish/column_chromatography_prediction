"""Create paired, seed-level summaries from the read-only verification and receipts."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

if __package__:
    from .design import ARMS, SEEDS, require
else:
    from design import ARMS, SEEDS, require

HERE = Path(__file__).resolve().parent
NRMSE = "combined_normalized_rmse"
METRICS = [NRMSE,"V1_rmse","V2_rmse","V1_r2","V2_r2"]
ORDERS = ("original","ascending")
CONTRASTS = [("S","N"),("Sprime","Nprime"),("Sprime","S"),("Nprime","N")]


def read(name):
    return json.loads((HERE/name).read_bytes())


def digest(name):
    return sha256((HERE/name).read_bytes()).hexdigest()


def write(name,records):
    with (HERE/f"{name}.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def contrasts(values):
    diffs = {}
    for a,b in CONTRASTS:
        for order in ORDERS:
            diffs[f"{order}_{a}_minus_{b}"] = values[f"{order}_{a}"]-values[f"{order}_{b}"]
        diffs[f"shift_{a}_minus_{b}"] = diffs[f"ascending_{a}_minus_{b}"]-diffs[f"original_{a}_minus_{b}"]
    for a in ARMS:
        diffs[f"shift_{a}"] = values[f"ascending_{a}"]-values[f"original_{a}"]
    return diffs


def summary(by_seed,higher_better):
    worst = (min if higher_better else max)(by_seed,key=by_seed.get)
    direction = 1 if higher_better else -1
    return dict(n=len(by_seed),mean=mean(by_seed.values()),median=median(by_seed.values()),
                negative=sum(v<0 for v in by_seed.values()),positive=sum(v>0 for v in by_seed.values()),
                favorable_direction=sum(v*direction>0 for v in by_seed.values()),
                worst_seed=worst,worst_delta=by_seed[worst],
                worst_degradation=max(0,-by_seed[worst]*direction))


def summarize(records):
    metrics,arms,pairs,stats,loo = [],[],[],[],[]
    for seed,r in records.items():
        for k in ["initial"]+[f"{o}_{a}" for o in ORDERS for a in ARMS]:
            row = r["metrics"][k]
            require(row["all_outputs_finite"],"non-finite development metric")
            order,arm = k.split("_") if k!="initial" else ("anchor","initial")
            metrics.append(dict(seed=seed,order=order,arm=arm,budget=333 if k=="initial" else 365,**row))
    for metric in METRICS:
        contrasts_by_seed = {}
        for seed,r in records.items():
            values = {f"{o}_{a}":r["metrics"][f"{o}_{a}"][metric] for o in ORDERS for a in ARMS}
            contrasts_by_seed[seed] = contrasts(values)
            pairs.append(dict(metric=metric,seed=seed,**values,**contrasts_by_seed[seed]))
        for o in ORDERS:
            for arm in ARMS:
                values = [records[s]["metrics"][f"{o}_{arm}"][metric] for s in SEEDS]
                arms.append(dict(metric=metric,order=o,arm=arm,n=len(values),mean=mean(values),median=median(values)))
        for name in contrasts_by_seed[SEEDS[0]]:
            by_seed = {s:diffs[name] for s,diffs in contrasts_by_seed.items()}
            base = dict(metric=metric,contrast=name)
            higher = metric.endswith("_r2")
            stats.append(dict(**base,**summary(by_seed,higher)))
            for omit in SEEDS:
                keep = {s:v for s,v in by_seed.items() if s!=omit}
                loo.append(dict(**base,omit=omit,**summary(keep,higher)))
    write("metrics",metrics)
    write("arm_summary",arms)
    write("paired",pairs)
    write("contrasts",stats)
    write("leave_one_out",loo)


def main():
    report=read("verified.json")
    with (HERE/"replay.csv").open() as f:
        sealed = {(int(r["seed"]),r["arm"]):r for r in csv.DictReader(f)}
    contract=read("training/contract.json")
    require(report["status"]=="PASS" and contract==report["source"]
            and contract["manifest_sha256"]==digest("replay.csv") and contract["dedup_sha256"]==digest("dedup.json")
            and contract["resolution_sha256"]==digest("resolved.json") and len(sealed)==20,
            "unbound verification")
    records = {r["seed"]:r for r in report["results"]}
    require(tuple(records)==SEEDS and len(report["results"])==5,"seed missing")
    receipts,history,groups = [],[],[]
    log = (HERE/"train_01.log").read_text().splitlines()
    for s,r in records.items():
        history.extend(r["trajectories"])
        groups.extend(r["development"])
        for a in ARMS:
            folder = f"training/seed_{s}/{a}"
            res = read(folder+"/result.json")
            intent = read(folder+"/intent.json")
            require(res==r["receipts"][a] and res["decision_sha256"]==sealed[s,a]["decision_sha256"]
                    and res["metrics"]==r["metrics"][f"ascending_{a}"] and all(res[k]==v for k,v in intent.items())
                    and res["contract_sha256"]==digest("training/contract.json")
                    and f"PASS {s} {a} "+digest(folder+"/result.json") in log
                    and res["api_requests"]==res["test_truth_access_count"]==res["new_gradient_banks"]==0,
                    "detached result or receipt")
            receipts.append(dict(seed=s,arm=a,**{k:res[k] for k in (
                "fit_seconds","training_seconds","diagnostic_seconds","anchor_seconds","selection_seconds",
                "api_requests","new_gradient_banks","test_truth_access_count",
                "decision_sha256","fit_sha256","checkpoint","physical_gpu_uuid")}))
    require(len(receipts)==len(history)==20 and len(groups)==15 and len({r["fit_sha256"] for r in receipts})==20,
            "incomplete run")
    write("cost",receipts)
    write("training_history",history)
    write("development",groups)
    summarize(records)
    lease, = [float(line.split()[1]) for line in log if line.startswith("LEASE_SECONDS")]
    timing = {k:sum(r[k] for r in receipts) for k in (
              "fit_seconds","training_seconds","diagnostic_seconds","anchor_seconds","selection_seconds")}
    ledger = dict(fits=20,new_gradient_banks=0,api_requests=0,test_truth_access_count=0,
                  physical_gpu_uuid=contract["gpu"],GPU_lease_seconds=lease,GPU_lease_hours=lease/3600,**timing,
                  CPU_replay_confirmation_seconds=json.loads((HERE/"replay_confirm.log").read_text().splitlines()[-1])["elapsed"],
                  CPU_full_audit_seconds=report["elapsed_seconds"])
    print(json.dumps(ledger,indent=2))
    (HERE/"cost.json").write_text(json.dumps(ledger,indent=2)+"\n")


if __name__=="__main__":
    main()
