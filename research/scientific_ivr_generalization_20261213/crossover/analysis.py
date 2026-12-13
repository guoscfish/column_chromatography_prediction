"""Paired first-step effects on authentic, independent S anchors."""
from pathlib import Path
import csv
import json
from hashlib import sha256
from statistics import mean,median
from .guard import require,match,SEEDS

HERE=Path(__file__).resolve().parent
CURVES=HERE.parents[1]/"scientific_ivr_overnight_20261213/s1n/tables/curves.csv"
STAGES={333:"N",365:"S1N",397:"S2N",429:"S3N",525:"S6N"}
NRMSE="combined_normalized_rmse"
METRICS=(NRMSE,"V1_rmse","V2_rmse","V1_r2","V2_r2")
SAME=("checkpoint_sha256","labeled_ids_hash","pool_ids_hash","init_sha256","dev_sha256")


def write(name,rows):
    with (HERE/f"{name}.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def pairs(results,*,historical_only=False):
    require(sha(CURVES)=="698bb131f653e097f1a7da74646c2ebe5a6a4f601b150d090b706a48f151ed8f","archive changed")
    with CURVES.open() as f:
        all_rows=list(csv.DictReader(f))
    rows={(r["strategy"],int(r["seed"]),int(r["budget"])):r for r in all_rows}
    require(len(rows)==len(all_rows)==275,"incomplete published curves")
    records=[]
    for start,route in STAGES.items():
        if start==397 and historical_only:
            continue
        for seed in SEEDS:
            end=start+32
            anchor=rows["S",seed,start]
            science=rows["S",seed,end]
            require(science["acquisition"]=="S","reference did not take scientific batch")
            if start==397:
                r=results[seed]
                match(r,verified=True,budget=429,seed=seed,original_source_sha256=anchor["fit_receipt_sha256"],
                      S_reference_sha256=science["fit_receipt_sha256"])
                require(all(r["S_metrics"][k]==float(science[k]) for k in METRICS),"third S result changed")
                numeric=r["development"]
                receipt=r["fit_receipt_sha256"]
                batch=r["b32_sha256"]
            else:
                initial=rows[route,seed,start]
                numeric=rows[route,seed,end]
                require(all(initial[k]==anchor[k] for k in SAME) and numeric["acquisition"]=="N",
                        "not a common S origin and N step")
                if start==525 and seed==2357:
                    require("a_recovery_2357" in numeric["source"] and "a_recovery_2357" in anchor["source"],
                            "missing supplemental 2357 recovery")
                receipt=numeric["fit_receipt_sha256"]
                batch=numeric["b32_sha256"]
            record=dict(start=start,endpoint=end,seed=seed,route=route,new_fit=int(start==397),
                        source=anchor["source"],source_receipt=anchor["fit_receipt_sha256"],
                        **{k:anchor[k] for k in SAME},S_receipt=science["fit_receipt_sha256"],N_receipt=receipt,
                        S_batch=science["b32_sha256"],N_batch=batch)
            for k in METRICS:
                a,b=float(science[k]),float(numeric[k])
                record[f"S_{k}"]=a
                record[f"N_{k}"]=b
                record[f"N_minus_S_{k}"]=b-a
            gap=record[f"N_minus_S_{NRMSE}"]
            record["relative_N_minus_S"]=gap/record[f"S_{NRMSE}"]
            record["N_better"]=int(gap<0)
            records.append(record)
    return records


def summary(records,start,metric,omit):
    rows=[r for r in records if r["start"]==start and r["seed"]!=omit]
    require(len(rows)==5-int(omit is not None),"missing paired seed")
    higher=metric.endswith("_r2")
    relative=metric=="relative_N_minus_S"
    sign=1 if higher else -1
    by_seed={r["seed"]:r[metric if relative else f"N_minus_S_{metric}"] for r in rows}
    worst=min(by_seed,key=lambda s:sign*by_seed[s])
    return dict(start=start,endpoint=start+32,metric=metric,omit=omit,n=len(rows),
           S_mean=None if relative else mean(r[f"S_{metric}"] for r in rows),
           N_mean=None if relative else mean(r[f"N_{metric}"] for r in rows),
           mean_difference=mean(by_seed.values()),median_difference=median(by_seed.values()),
           N_wins=sum(sign*v>0 for v in by_seed.values()),S_wins=sum(sign*v<0 for v in by_seed.values()),
           ties=sum(v==0 for v in by_seed.values()),worst_seed=worst,worst_difference=by_seed[worst],
           worst_degradation=max(0,-sign*by_seed[worst]))


def main():
    report=read(HERE/"verified.json")
    results={r["seed"]:r for r in report["rows"]}
    require(report["status"]=="PASS" and tuple(results)==SEEDS and len(report["rows"])==5,"not all verified")
    costs=[]
    for s,r in results.items():
        receipt=HERE/"results/receipts"/f"seed_{s}_L429.json"
        require(sha(receipt)==r["receipt"] and all(r[k]==v for k,v in read(receipt).items()),
                "wrong result receipt")
        audit=r["acquisition"]
        require(not audit["gradient_cache_reused"] and audit["gradient_backend"]=={"engine":"row"},
                "check cache reuse accounting")
        costs.append(dict(seed=s,bank_seconds=audit["gradient_bank_seconds"],gain=audit["initial_risk"]-audit["final_risk"],
                          greedy_seconds=audit["elapsed_seconds"],common_rows=r["common_rows"],
                          **{k:r[k] for k in ("training_seconds","selection_wall_seconds","fit_wall_seconds",
                             "diagnostic_wall_seconds","physical_gpu_uuid","api_requests","test_truth_access_count",
                             "bank_receipt_sha256","selection_sha256","receipt")}))
    leases={}
    for p in (HERE/"logs").glob("seed_*"):
        for line in p.read_text().splitlines():
            if line.startswith("LEASE_SECONDS "):
                _,seed,duration=line.split()
                require(int(seed) not in leases,"multiple GPU sessions, check ledger")
                leases[int(seed)]=float(duration)
    require(set(leases)==set(SEEDS),"missing lease timing")
    for r in costs:
        r["GPU_lease_seconds"]=leases[r["seed"]]
    total=dict(fits=5,new_gradient_banks=5,api_requests=0,test_truth_access_count=0,
               GPU_lease_hours=sum(leases.values())/3600,
               **{k:sum(r[k] for r in costs) for k in costs[0] if k.endswith("seconds")})
    (HERE/"cost.json").write_text(json.dumps(total,indent=2)+"\n")
    write("cost",costs)
    rec=pairs(results)
    write("paired",rec)
    write("L397", [r for r in rec if r["start"]==397])
    for filename,omit in (("summary",[None]),("leave_one_out",SEEDS)):
        write(filename,[summary(rec,start,k,s) for k in (*METRICS,"relative_N_minus_S")
                        for start in STAGES for s in omit])
    print(json.dumps(total,indent=2))


if __name__=="__main__":
    main()
