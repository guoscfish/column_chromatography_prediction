"""Read only hash-checked summaries, check additivity, and compute paired sensitivities."""
from collections import defaultdict
import csv
import hashlib
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
AGG = HERE / "aggregate"
MANIFEST = HERE.parents[1] / "scientific_ivr_overnight_20261213/s1n/tables/curves.csv"
SEEDS = (157,887,2357,6101,12203)
ARMS = ("N","S","S1N","S3N","S6N")
BUDGETS = tuple(range(333,654,32))
PAIRS = (("S3N","S6N"),("S3N","N"),("S1N","S3N"))
WEIGHTS = {"row":("sse","rows"), "macro":("molecular_sum","molecules")}
STRATA = ("seen","u_only")
GROUPS = ("all",*STRATA,"omit_9")
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()


def check(ok, text):
    if not ok:
        raise ValueError(text)


def near(x,y,tolerance=2e-12):
    check(isclose(float(x),float(y),rel_tol=0,abs_tol=tolerance),f"not equal: {x} vs {y}")


def read(path):
    with path.open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    return [{k:(int(v) if k in ("seed","budget","rows","molecules") else v) for k,v in r.items()} for r in rows]


def index(rows,*keys):
    out = {tuple(r[k] for k in keys):r for r in rows}
    check(len(out)==len(rows),f"duplicate key {keys}")
    return out


def write(name, rows):
    with (HERE / (name+".csv")).open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def area(values):
    check(len(values)==11,"incomplete trajectory")
    return sum((a+b)/2 for a,b in zip(values,values[1:]))/10


def score_check(r):
    for w,(field,count) in WEIGHTS.items():
        if r[count]:
            near(r[w+"_nrmse"],sqrt(float(r[field])/r[count]))
        else:
            check(r[w+"_nrmse"]=="" and float(r[field])==0,"filled empty support")


def partition(total,parts):
    for name in ("rows","molecules","sse","molecular_sum"):
        near(total[name],sum(float(r[name]) for r in parts),5e-11)


def audit():
    receipt = json.loads((AGG / "verification.json").read_text())
    check(sha(MANIFEST)==receipt["sha256_manifest"] and sha(HERE/"CONTRACT.md")==receipt["sha256_protocol"],
          "trajectory manifest or analysis protocol changed")
    for filename,digest in receipt["code"].items():
        check(sha(HERE/filename)==digest, "extraction code changed")
    for filename,digest in receipt["files"].items():
        check(sha(AGG/(filename+".csv"))==digest, "aggregate changed")
    check(all(receipt[k]==0 for k in ("test_truth_access_count","new_fits","new_gradient_banks","api_requests","gpu_seconds")),
          "unexpected resource or label access")
    for r in receipt["controls"]:
        split = HERE.parents[2] / f"studies/active_learning/qgeognn_v2_row_sequential_b32/splits/row_seed_{r['seed']}.csv"
        check(r["role"]=="validation" and r["requested_rows"]==416 and sha(split)==r["split_sha256"], "split drift")
    source = index(read(MANIFEST),"seed","strategy","budget")
    nodes = index(read(AGG/"nodes.csv"),"seed","arm","budget")
    curves = index(read(AGG/"curves.csv"),"seed","arm","budget","group")
    dynamic = index(read(AGG/"dynamic.csv"),"seed","budget","left","right","arm","group")
    uncovered = index(read(AGG/"uncovered.csv"),"seed","budget","arm")
    check(len(nodes)==len(source)==275 and set(nodes)==set(source) and len(curves)==1155
          and len(dynamic)==1320 and len(uncovered)==275,"unexpected support")
    for r in [*curves.values(),*dynamic.values(),*uncovered.values(),*read(AGG/"difficulty.csv")]:
        score_check(r)
    for key,r in nodes.items():
        seed,arm,b = key
        parent = source[key]
        check(r["fit_sha256"]==parent["fit_receipt_sha256"] and r["checkpoint_sha256"]==parent["checkpoint_sha256"]
              and r["dev_sha256"]==parent["dev_sha256"] and float(r["max_metric_error"])<=2e-7
              and r["transition"]==("initial" if b==333 else "PASS"),"source binding")
        total = curves[(*key,"all")]
        near(total["row_nrmse"],parent["combined_normalized_rmse"],3e-7)
        check(total["rows"]==416 and curves[(*key,"outside")]["rows"]==0,"wrong development support")
        partition(total,[curves[(*key,g)] for g in STRATA])
        for g in STRATA:
            for name in ("rows","molecules"):
                near(curves[(*key,g)][name],curves[seed,"N",333,g][name])
        for left,right in PAIRS:
            if arm not in (left,right):
                continue
            sides = ("both","left","right","neither")
            parts = [dynamic[seed,b,left,right,arm,g] for g in sides]
            partition(curves[(*key,"u_only")],parts)
            for g in sides:
                for name in ("rows","molecules"):
                    near(dynamic[seed,b,left,right,left,g][name],dynamic[seed,b,left,right,right,g][name])
    print("PASS 275 trajectory nodes, 250 transitions, matched curves, static and dynamic partitions")
    print("Max reported metric deviation",max(float(x["max_metric_error"]) for x in nodes.values()))
    print("Max float64 row deviation",max(abs(float(x["row_float64"])-float(x["reported"])) for x in nodes.values()))
    return curves


def score_series(curves,seed,arm,group,weight):
    if group=="omit_9" and seed!=6101:
        group="all"
    records = [curves[seed,arm,b,group] for b in BUDGETS]
    check(len({(r["rows"],r["molecules"]) for r in records})==1,"support changed across budgets")
    return [float(r[weight+"_nrmse"]) for r in records]


def stats(xs):
    values = list(xs.values())
    return dict(n=len(xs),mean=mean(values),median=median(values),improved=sum(x<0 for x in values),
                tied=sum(x==0 for x in values),maximum=max(values),worst_seed=max(xs,key=xs.get),
                worst_degradation=max(0,max(values)))


def summarize_pairs(rows, dimensions):
    grouped = defaultdict(dict)
    for r in rows:
        key = tuple(r[k] for k in dimensions)
        check(r["seed"] not in grouped[key],"duplicate seed in summary")
        grouped[key][r["seed"]] = r["delta"]
    result = []
    for key,values in grouped.items():
        check(set(values)==set(SEEDS),"missing seed")
        for omit in (None,*SEEDS):
            retained = {k:v for k,v in values.items() if k!=omit}
            result.append(dict(**dict(zip(dimensions,key)),omit=omit,**stats(retained)))
    return result


def trajectory_scores(c):
    scores, pairs, means = [], [], []
    for group in GROUPS:
        for weight in WEIGHTS:
            seq = {(seed,a):score_series(c,seed,a,group,weight) for seed in SEEDS for a in ARMS}
            for seed in SEEDS:
                for arm in ARMS:
                    values = seq[seed,arm]
                    scores.append(dict(seed=seed,arm=arm,group=group,weighting=weight,
                                       aulc=area(values),L653=values[-1],L365=values[1]))
                for left,right in (*PAIRS,("S","N")):
                    for label,func in (("aulc",area),("L653",lambda x:x[-1]),("L365",lambda x:x[1])):
                        if (left=="S")!=(label=="L365"):
                            continue
                        a,b = func(seq[seed,left]),func(seq[seed,right])
                        pairs.append(dict(seed=seed,group=group,weighting=weight,left=left,right=right,
                                          endpoint=label,left_value=a,right_value=b,delta=a-b))
            for arm in ARMS:
                for i,b in enumerate(BUDGETS):
                    xs = [seq[s,arm][i] for s in SEEDS]
                    means.append(dict(group=group,weighting=weight,arm=arm,budget=b,n=len(xs),
                                      mean=mean(xs),median=median(xs)))
    write("scores",scores)
    write("mean_curves",means)
    write("paired",pairs)
    write("summary",summarize_pairs(pairs,("group","weighting","left","right","endpoint")))


def components(total_a,total_b,sub_a,sub_b,weight):
    """Signed contributions to a *global* RMSE difference on a common support."""
    numerator,count = WEIGHTS[weight]
    check(total_a[count]==total_b[count] and sub_a[count]==sub_b[count],"different denominators")
    denom = float(total_a[weight+"_nrmse"])+float(total_b[weight+"_nrmse"])
    return (float(sub_a[numerator])-float(sub_b[numerator])) / (total_a[count]*denom) if denom else 0.


def decompose(c):
    nodes, integrated = [], []
    for seed in SEEDS:
        for left,right in PAIRS:
            for w in WEIGHTS:
                series = defaultdict(list)
                for b in BUDGETS:
                    a,r = (c[seed,arm,b,"all"] for arm in (left,right))
                    total = float(a[w+"_nrmse"])-float(r[w+"_nrmse"])
                    splits = {g:components(a,r,c[seed,left,b,g],c[seed,right,b,g],w) for g in STRATA}
                    near(sum(splits.values()),total)
                    base = dict(seed=seed,left=left,right=right,weighting=w)
                    nodes.append(dict(**base,budget=b,**splits,total=total,residual=total-sum(splits.values())))
                    for k,val in dict(**splits,total=total).items():
                        series[k].append(val)
                pieces = {g:area(series[g]) for g in (*STRATA,"total")}
                near(pieces["seen"]+pieces["u_only"],pieces["total"])
                for g,x in pieces.items():
                    integrated.append(dict(**base,component=g,delta=x))
    write("contribution_nodes",nodes)
    write("contribution_aulc",integrated)
    summary = summarize_pairs(integrated,("left","right","weighting","component"))
    lookup = index(summary,"left","right","weighting","omit","component")
    for r in summary:
        if r["component"]=="total":
            key = r["left"],r["right"],r["weighting"],r["omit"]
            near(r["mean"],sum(lookup[(*key,g)]["mean"] for g in STRATA))
    write("contribution_summary",summary)
    print("PASS full-curve decomposition for all seeds and leave-one-out means; max node residual",
          max(abs(r["residual"]) for r in nodes))


def deletion_bounds():
    # Each seed may independently omit zero or one whole molecular cluster.
    # This also bounds omissions of one *common* molecule across every split.
    all_pairs = [r for r in read(HERE/"paired.csv") if r["group"]=="all" and r["endpoint"]!="L365"]
    dims = ("left","right","weighting","endpoint")
    paired = index(all_pairs,*dims,"seed")
    cases = read(AGG/"molecule_deletion.csv")
    by_seed = index(cases,*dims,"seed")
    check(set(paired)==set(by_seed),"missing deletion audit")
    result = []
    for key in sorted(set(k[:-1] for k in by_seed)):
        group = [by_seed[(*key,s)] for s in SEEDS]
        baseline = [float(paired[(*key,s)]["delta"]) for s in SEEDS]
        low = mean(min(float(r["minimum"]),x) for r,x in zip(group,baseline))
        high = mean(max(float(r["maximum"]),x) for r,x in zip(group,baseline))
        check(low<=mean(baseline)<=high,"invalid deletion bounds")
        result.append(dict(**dict(zip(dims,key)),baseline=mean(baseline),
                           minimum=low,maximum=high,sign_stable=int(high<0 or low>0)))
    write("deletion_bounds",result)


def coverage_snapshot():
    # Dynamic groups are descriptive snapshots only. No averaging across budgets.
    data = index(read(AGG/"dynamic.csv"),"seed","budget","left","right","group","arm")
    out = []
    for left,right in PAIRS:
        for b in BUDGETS:
            for group in ("both","left","right","neither"):
                for seed in SEEDS:
                    a,r = [data[seed,b,left,right,group,arm] for arm in (left,right)]
                    out.append(dict(seed=seed,left=left,right=right,budget=b,group=group,
                                    rows=a["rows"],molecules=a["molecules"],
                                    sse_delta=float(a["sse"])-float(r["sse"]) if a["rows"] else None))
    write("coverage_snapshot",out)


if __name__=="__main__":
    curves = audit()
    trajectory_scores(curves)
    decompose(curves)
    deletion_bounds()
    coverage_snapshot()
