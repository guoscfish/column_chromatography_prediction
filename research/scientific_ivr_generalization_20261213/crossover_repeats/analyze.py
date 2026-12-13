"""Use seeds as the paired units. Average member metrics before each hindsight comparison."""
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean,median,stdev
if __package__:
    from .freeze import SEEDS,STARTS,METRIC,build
else:
    from freeze import SEEDS,STARTS,METRIC,build

HERE=Path(__file__).resolve().parent
ARMS=("S","N")
MEMBERS=(0,1,2)
METRICS=(METRIC,"V1_rmse","V2_rmse","V1_r2","V2_r2")
SETS={"all":(0,1,2),"new":(1,2),"m0":(0,),"m1":(1,),"m2":(2,)}


def require(value):
    if not value:
        raise ValueError("inconsistent repeat receipts or pairing")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def table(filename,rows):
    with (HERE/f"{filename}.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verified():
    out=HERE/"output"
    report=read(HERE/"verified.json")
    run=read(out/"run.json")
    pilot=read(out/"pilot.json")
    require(report["status"]==pilot["status"]=="PASS" and report["cache_replays"]==40 and
            pilot["cache_replays"]==8 and run==report["run"]==pilot["run"]==read(HERE/"preflight.log")
            and run["controls"]==sha(out/"controls.json") and read(HERE/"manifest.json")==build())
    require([r for r in report["rows"] if r["seed"]==157]==pilot["rows"])
    for name,value in run["programs"].items():
        require(sha(HERE/name)==value)
    rows={(r["seed"],r["target"]-32,r["arm"],r["member"]):r for r in report["rows"]}
    require(len(report["rows"])==60 and set(rows)==
            {(s,b,a,m) for s in SEEDS for b in STARTS for a in ARMS for m in MEMBERS})
    for (s,b,a,m),r in rows.items():
        require(r["test_truth_access_count"]==r["unlabeled_truth_count"]==r["api_calls"]==r["gradient_banks"]==0)
        require(r["initialization"]==s+2000003+1000033*m and r["training_seed"]==s+3000017+1000033*m)
        require(r["all_outputs_finite"] and r["kind"]==("new" if m else "member0"))
        group=read(out/f"groups/L{b+32}/seed_{s}.json")
        require(group["run_sha"]==sha(out/"run.json") and r in group["rows"])
        if m:
            root=out/f"fits/L{b+32}/seed_{s}/{a}/member_{m}"
            receipt=root/"result.json"
            request=root/"intent.json"
            require(r==read(receipt) and r["intent"]==sha(request) and
                    read(request)["run_sha"]==sha(out/"run.json") and
                    report["result_hashes"][f"{s}_{b+32}_{a}_{m}"]==sha(receipt))
    return rows


def classify(delta):
    return "N" if delta<0 else "S" if delta>0 else "tie"


def paired(data,start,seed,members,metric):
    s,n=(mean(data[seed,start,arm,m][metric] for m in members) for arm in ARMS)
    return s,n,n-s


def aggregate(pairs,higher=False):
    a=mean(p[0] for p in pairs.values())
    b=mean(p[1] for p in pairs.values())
    d={s:p[2] for s,p in pairs.items()}
    opt=max if higher else min
    sign=1 if higher else -1
    truth=mean(opt(x,y) for x,y,_ in pairs.values())
    worst=min(d,key=lambda s:sign*d[s])
    best=opt(a,b)
    return dict(n=len(pairs),S=a,N=b,N_minus_S=mean(d.values()),median_delta=median(d.values()),
                N_wins=sum(sign*v>0 for v in d.values()),S_wins=sum(sign*v<0 for v in d.values()),
                ties=sum(v==0 for v in d.values()),worst_seed=worst,worst_delta=d[worst],
                worst_degradation=max(0,-sign*d[worst]),
                best_fixed="tie" if a==b else "N" if best==b else "S",
                best_fixed_value=best,perfect=truth,room_over_fixed=max(0,sign*(truth-best)))


def stats(data):
    tech=[]
    for b in STARTS:
        for s in SEEDS:
            for a in ARMS:
                for m in MEMBERS:
                    tech.append(dict(seed=s,start=b,arm=a,member=m,
                                     combined_normalized_rmse=data[s,b,a,m][METRIC]))
    table("tech",tech)
    table("metrics",[dict(seed=r["seed"],start=r["start"],arm=r["arm"],member=r["member"],
                          **{k:data[r["seed"],r["start"],r["arm"],r["member"]][k] for k in METRICS})
                     for r in tech])
    flips=[]
    individual=[]
    summaries=[]
    loo=[]
    for start in STARTS:
        for seed in SEEDS:
            m0,m1,m2=[paired(data,start,seed,[m],METRIC) for m in MEMBERS]
            s,n,d=paired(data,start,seed,MEMBERS,METRIC)
            new=paired(data,start,seed,(1,2),METRIC)[2]
            ds=[r[2] for r in (m0,m1,m2)]
            flips.append(dict(seed=seed,start=start,S=s,N=n,S_sd=stdev(r[0] for r in (m0,m1,m2)),
                        N_sd=stdev(r[1] for r in (m0,m1,m2)),m0=ds[0],m1=ds[1],m2=ds[2],
                        new_mean=new,all_mean=d,delta_sd=stdev(ds),span=max(ds)-min(ds),
                        winner0=classify(ds[0]),winner_new=classify(new),winner_all=classify(d),
                        N_wins=sum(x<0 for x in ds),S_wins=sum(x>0 for x in ds),ties=sum(x==0 for x in ds),
                        any_sign_change=min(ds)<0<max(ds),strict_unanimity=min(ds)>0 or max(ds)<0,
                        flips_vs_m0=sum(x*ds[0]<0 for x in ds[1:]),new_flips_m0=new*ds[0]<0,
                        all_flips_m0=d*ds[0]<0))
        for k in METRICS:
            for label,members in SETS.items():
                pairs={s:paired(data,start,s,members,k) for s in SEEDS}
                base=dict(start=start,metric=k,members=label)
                for s,(left,right,delta) in pairs.items():
                    individual.append(dict(**base,seed=s,S=left,N=right,N_minus_S=delta))
                    sub={t:v for t,v in pairs.items() if t!=s}
                    loo.append(dict(**base,omit=s,**aggregate(sub,k.endswith("_r2"))))
                summaries.append(dict(**base,**aggregate(pairs,k.endswith("_r2"))))
    table("flips",flips)
    table("paired",individual)
    table("summary",summaries)
    table("leave_one_out",loo)
    table("headroom",[r for r in summaries if r["metric"]==METRIC])


def costs(data):
    leases={}
    fit_times={}
    for p in sorted((HERE/"logs").glob("seed_*")):
        for line in p.read_text().splitlines():
            if line.startswith("LEASE_SECONDS "):
                _,seed,start,value=line.split()
                key=(int(seed),int(start))
                require(key not in leases)
                leases[key]=float(value)
            if line.startswith("SEALED "):
                _,seed,target,arm,m,value,status,dt=line.split()
                key=(int(seed),int(target)-32,arm,int(m))
                require(key not in fit_times and status=="unstarted" and abs(float(value)-data[key][METRIC])<1e-7)
                fit_times[key]=float(dt)
    require(len(leases)==10 and len(fit_times)==40)
    items=[]
    for key,r in data.items():
        s,b,a,m=key
        if not m:
            continue
        items.append(dict(seed=s,start=b,arm=a,member=m,fit_and_validation_seconds_rounded=fit_times[key],
             **{k:r[k] for k in ("gpu","initialization","training_seed","training_seconds","epochs","best_epoch",
                 "api_calls","gradient_banks","test_truth_access_count","audit","fit_contract_hash","checkpoint_sha256")}))
    table("cost",items)
    table("leases",[dict(seed=s,start=b,GPU_lease_seconds=dt) for (s,b),dt in leases.items()])
    total=dict(fits=40,member0_reused=20,new_gradient_banks=0,api_requests=0,test_truth_access_count=0,
               training_seconds=sum(r["training_seconds"] for r in items),
               fit_and_validation_seconds_rounded=round(sum(fit_times.values()),2),
               GPU_lease_seconds=sum(leases.values()),GPU_lease_hours=sum(leases.values())/3600,
               physical_gpu_uuid=items[0]["gpu"],CPU_cache_audit_seconds=read(HERE/"verified.json")["wall_seconds"])
    (HERE/"cost.json").write_text(json.dumps(total,indent=2)+"\n")
    print(json.dumps(total,indent=2))


if __name__=="__main__":
    data=verified()
    stats(data)
    costs(data)
