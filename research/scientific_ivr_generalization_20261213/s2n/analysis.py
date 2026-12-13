"""Append a fully verified SSN→N trajectory. Partial studies cannot enter any contrast."""
import csv
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import mean,median

from .guard import require,match,SEEDS,METRIC,BUDGETS,START
from .assess import decision

HERE=Path(__file__).resolve().parent
HIST=HERE.parents[1]/"scientific_ivr_overnight_20261213/s1n/tables"
OUT=HERE/"tables"
ARMS=("S2N","S3N","S1N","S6N","S","N")
METRICS=(METRIC,"V1_rmse","V2_rmse","V1_r2","V2_r2")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(filename,rows):
    with (OUT/f"{filename}.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def area(y):
    require(len(y)==len(BUDGETS) and all(map(math.isfinite,y)),"incomplete curve")
    return (sum(y[1:-1])+.5*(y[0]+y[-1]))/10


def decompose(a,b):
    require(a[:3]==b[:3],"prefix changed")
    total=area(a)-area(b)
    delta=[x-y for x,y in zip(a,b)]
    first_interval=delta[3]/20
    first_node=delta[3]/10
    rest=(delta[3]/2+sum(delta[4:-1])+delta[-1]/2)/10
    after=(sum(delta[4:-1])+delta[-1]/2)/10
    require(abs(first_interval+rest-total)<1e-12 and abs(first_node+after-total)<1e-12,
            "AULC decomposition drift")
    return dict(aulc=total,delta429=delta[3],first_interval=first_interval,
                remaining_intervals=rest,first_node=first_node,later_nodes=after,
                L429_653_rescaled=rest*10/7,delta653=delta[-1])


def verified():
    gate=read(HERE/"gate.json")
    criterion=decision()
    require(criterion["eligible"] and criterion==read(HERE/"decision.json"),"did not qualify")
    match(gate,**{k:v for k,v in criterion.items() if k!="source_sha256"})
    report=read(HERE/"verified.json")
    match(report,status="PASS",gate=gate)
    prefix=read(HERE.parent/"crossover/verified.json")
    cross={r["seed"]:r for r in prefix["rows"]}
    require(len(cross)==5 and len(report["rows"])==5,"missing sources")
    for seed in SEEDS:
        rows=report["rows"][str(seed)]
        require(len(rows)==7 and [r["budget"] for r in rows]==list(BUDGETS[4:]),"bad sequence")
        for item in rows:
            budget=item["budget"]
            file=f"seed_{seed}_L{budget}.json"
            receipt=HERE/"results/receipts"/file
            contract=HERE/f"results/contracts/seed_{seed}.json"
            match(item,**read(receipt))
            match(item,receipt=sha(receipt),verified=True,seed=seed,contract_sha256=sha(contract),
                  api_requests=0,test_truth_access_count=0)
            match(read(contract),source_receipt_sha256=cross[seed]["fit_receipt_sha256"],
                  prefix_admission_sha256=sha(HERE/f"results/audit/seed_{seed}.json"),
                  budgets=list(BUDGETS[3:]),main_fit_cap=7)
            match(item["acquisition"],labeled_rows=budget-32,reference_rows=3330-budget+32,
                  reference="current_u",gradient_backend={"engine":"row"})
        require(len(set(r["physical_gpu_uuid"] for r in rows))==1,"device changed within continuation")
    require(report["rows"]["157"][0]==read(HERE/"results/pilot.json"),"unverified pilot")
    return {s:[cross[s],*report["rows"][str(s)]] for s in SEEDS}


def curves(new):
    require(sha(HIST/"curves.csv")=="698bb131f653e097f1a7da74646c2ebe5a6a4f601b150d090b706a48f151ed8f",
            "historical curves changed")
    with (HIST/"curves.csv").open() as f:
        records=[{**r,"new_fit":0} for r in csv.DictReader(f)]
    original={(int(r["seed"]),r["strategy"],int(r["budget"])):r for r in records}
    require(len(original)==len(records)==275,"missing references")
    for s in SEEDS:
        for b in BUDGETS[:3]:
            records.append(dict(original[s,"S",b],strategy="S2N"))
        require(new[s][0]["original_source_sha256"]==original[s,"S",397]["fit_receipt_sha256"],"wrong N origin")
        for i,r in enumerate(new[s],3):
            acq=r["acquisition"]
            study="crossover" if i==3 else "s2n"
            records.append(dict(strategy="S2N",round=i,acquisition="N",new_fit=int(i>3),**r["development"],
                source=f"scientific_ivr_generalization_20261213/{study}/results/continuation/rounds/N-{s}/round_{i:02d}",
                **{k:r[k] for k in ("seed","budget","fit_receipt_sha256","checkpoint_sha256","labeled_ids_hash",
                    "pool_ids_hash","fit_wall_seconds","diagnostic_wall_seconds","selection_sha256","reveal_sha256",
                    "b32_sha256","physical_gpu_uuid")},
                init_sha256=original[s,"S",397]["init_sha256"],dev_sha256=original[s,"S",397]["dev_sha256"],
                train_seconds=r["training_seconds"],selection_seconds=r["selection_wall_seconds"],
                gradient_seconds=acq["gradient_bank_seconds"],cached=acq["gradient_cache_reused"]))
    data={(int(r["seed"]),r["strategy"],int(r["budget"])):r for r in records}
    require(len(data)==len(records)==330,"incomplete grid")
    return data


def totals(scores,higher=False):
    sign=1 if higher else -1
    worst=min(scores,key=lambda s:sign*scores[s])
    return dict(n=len(scores),mean=mean(scores.values()),median=median(scores.values()),
                wins=sum(v*sign>0 for v in scores.values()),worst_seed=worst,worst_delta=scores[worst],
                worst_degradation=max(0,-sign*scores[worst]))


def analyze(data):
    y={(s,a):[float(data[s,a,b][METRIC]) for b in BUDGETS] for s in SEEDS for a in ARMS}
    endpoints=[]
    hits=[]
    components=[]
    summary=[]
    for s in SEEDS:
        components.append(dict(seed=s,**decompose(y[s,"S2N"],y[s,"S3N"])))
        for arm in ARMS:
            values=y[s,arm]
            endpoints.append(dict(seed=s,strategy=arm,aulc=area(values),
                                  **{k:float(data[s,arm,653][k]) for k in METRICS}))
            for name,threshold in [("N653",y[s,"N"][-1])]+[(str(x),x) for x in (.60,.55,.50,.45)]:
                first=next((b for b,v in zip(BUDGETS,values) if v<=threshold),None)
                sustained=next((b for j,b in enumerate(BUDGETS) if max(values[j:])<=threshold),None)
                hits.append(dict(seed=s,strategy=arm,threshold=name,target=threshold,first=first,
                                 sustained=sustained,censored=first is None))
    by={(r["seed"],r["strategy"]):r for r in endpoints}
    with (HIST/"endpoints.csv").open() as f:
        for item in csv.DictReader(f):
            base=by[int(item["seed"]),item["strategy"]]
            require(all(abs(float(item[k])-base[k])<1e-12 for k in ("aulc",*METRICS)),"reference changed")
    paired=[]
    contrasts=[]
    loo=[]
    step=[]
    for a in ARMS:
        for k in ("aulc",*METRICS):
            values=[by[s,a][k] for s in SEEDS]
            summary.append(dict(strategy=a,metric=k,mean=mean(values),median=median(values)))
        if a=="S2N":
            continue
        for k in ("aulc",*METRICS):
            d={s:by[s,"S2N"][k]-by[s,a][k] for s in SEEDS}
            for s in SEEDS:
                paired.append(dict(seed=s,metric=k,left="S2N",right=a,left_value=by[s,"S2N"][k],
                                   right_value=by[s,a][k],delta=d[s]))
                sub={u:v for u,v in d.items() if u!=s}
                loo.append(dict(omit=s,left="S2N",right=a,metric=k,**totals(sub,k.endswith("_r2"))))
            contrasts.append(dict(left="S2N",right=a,metric=k,**totals(d,k.endswith("_r2"))))
        for j,b in enumerate(BUDGETS):
            d={s:y[s,"S2N"][j]-y[s,a][j] for s in SEEDS}
            step.append(dict(left="S2N",right=a,budget=b,**totals(d)))
    part_stats=[]
    for name in components[0]:
        if name=="seed":
            continue
        for omit in (None,*SEEDS):
            vals={row["seed"]:row[name] for row in components if row["seed"]!=omit}
            part_stats.append(dict(metric=name,omit=omit,**totals(vals)))
    threshold_summary=[]
    for a in ARMS:
        for name in ("N653","0.6","0.55","0.5","0.45"):
            for measure in ("first","sustained"):
                vals=[r[measure] for r in hits if r["strategy"]==a and r["threshold"]==name and r[measure] is not None]
                threshold_summary.append(dict(strategy=a,threshold=name,measure=measure,n_reached=len(vals),
                    mean_if_all=mean(vals) if len(vals)==5 else None,median_if_all=median(vals) if len(vals)==5 else None))
    curve_summary=[]
    for a in ARMS:
        for b in BUDGETS:
            row=dict(strategy=a,budget=b)
            for k in METRICS:
                vals=[float(data[s,a,b][k]) for s in SEEDS]
                row[k+"_mean"]=mean(vals)
                row[k+"_median"]=median(vals)
            curve_summary.append(row)
    for name,table in (("curves",list(data.values())),("curve_summary",curve_summary),("endpoints",endpoints),
                       ("endpoints_summary",summary),("paired",paired),("contrasts",contrasts),
                       ("leave_one_out",loo),("decomposition",components),("parts_summary",part_stats),
                       ("step_summary",step),("first_hit",hits),("threshold_summary",threshold_summary)):
        write(name,table)


def cost(new):
    leases={}
    for log in (HERE/"logs").glob("gpu*"):
        for line in log.read_text().splitlines():
            if line.startswith("LEASE_SECONDS "):
                _,seed,budget,elapsed=line.split()
                key=(int(seed),int(budget))
                require(key not in leases,"multiple GPU leases, inspect log")
                leases[key]=float(elapsed)
    require(len(leases)==35,"missing timings")
    costs=[]
    for s in SEEDS:
        for r in new[s][1:]:
            acq=r["acquisition"]
            costs.append(dict(seed=s,budget=r["budget"],gpu=r["physical_gpu_uuid"],
                bank_seconds=acq["gradient_bank_seconds"],cached=acq["gradient_cache_reused"],
                greedy_seconds=acq["elapsed_seconds"],GPU_lease_seconds=leases[s,r["budget"]],
                **{k:r[k] for k in ("selection_wall_seconds","diagnostic_wall_seconds","fit_wall_seconds",
                  "training_seconds","bank_receipt_sha256","receipt")}))
    require(len({r["receipt"] for r in costs})==len({r["bank_receipt_sha256"] for r in costs})==35,
            "duplicate receipts")
    write("cost",costs)
    totals=dict(fits=35,new_gradient_banks=sum(not r["cached"] for r in costs),api_requests=0,
                test_truth_access_count=0,GPU_lease_hours=sum(leases.values())/3600,
                **{k:sum(r[k] for r in costs) for k in costs[0] if k.endswith("seconds")})
    (HERE/"cost.json").write_text(json.dumps(totals,indent=2)+"\n")
    print(json.dumps(totals))


if __name__=="__main__":
    records=verified()
    OUT.mkdir(exist_ok=True)
    analyze(curves(records))
    cost(records)
