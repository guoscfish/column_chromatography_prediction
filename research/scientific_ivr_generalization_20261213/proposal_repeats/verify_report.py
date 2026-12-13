"""Check numeric consistency, ranking stability and resource totals from public receipts."""
from argparse import ArgumentParser
import csv
import math
from statistics import mean,median

from analysis import OUT,PUB,ingest,manifest,write
from rules import ARMS,ERR,PAIR,SEEDS,check,read,sha


def table(name):
    with (OUT/f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def near(actual,expected):
    check(math.isclose(float(actual),expected,abs_tol=1e-12,rel_tol=0), "unexpected numeric comparison")


def run(strict=False):
    lock=manifest()
    aggregates={(int(x["seed"]),x["view"]):x for x in table("seed_means")}
    per_member={(int(x["seed"]),int(x["member"])):x for x in table("member_pairs")}
    volatility={int(x["seed"]):x for x in table("dispersion")}
    check(len(aggregates)==len(per_member)==15 and len(volatility)==5,"missing planned rows")
    cost=read(OUT/"cost.json")
    attempts=0
    rows=[]
    for s in SEEDS:
        score,record,status=ingest(s,lock)
        if strict:
            check(score is not None and (PUB/f"seed_{s}/group.json").is_file(),"source group incomplete")
            check(sha(PAIR/f"scores/{s}.json")==sha(PUB/f"seed_{s}/score.json"),"score file mismatch")
            check(all(x["status"]=="SCIENTIFIC_REJECTED" or
                      (x["status"] in ("COMPLETE","REUSED_IDENTICAL_ORDER") and x["primary_public_copy"]) for x in status),
                  "primary public receipt missing")
        attempts+=sum(r["kind"]=="new" for r in record.values() if r["arm"] in ARMS)
        row=dict(seed=s,status_a=status[0]["status"],status_b=status[1]["status"],
                 selected=score["selected"] if score else None,complete=volatility[s]["complete"]=="True")
        if not row["complete"]:
            check(not aggregates[s,"three"]["chosen_minus_equal"],"incomplete pair imputed")
            rows.append(row)
            continue
        pick=score["selected"]
        other="b" if pick=="a" else "a"
        gaps=[]
        lower=[]
        for m in range(3):
            chosen=record[pick,m][ERR]
            rival=record[other,m][ERR]
            delta=(chosen-rival)/2
            gap=chosen-rival
            gaps.append(gap)
            lower.append(min(chosen,rival))
            row[f"chosen_minus_equal_m{m}"]=delta
            near(per_member[s,m]["chosen_minus_equal"],delta)
        r=aggregates[s,"three"]
        near(r["chosen_minus_equal"],mean(gaps)/2)
        near(r["chosen_minus_oracle"],max(mean(gaps),0))
        near(r["oracle_minus_equal"],-abs(mean(gaps))/2)
        near(r["member_oracle"],mean(lower))
        near(r["oracle_gap"],float(r["oracle"])-mean(lower))
        near(aggregates[s,"additional"]["chosen_minus_equal"],mean(gaps[1:])/2)
        near(aggregates[s,"member0"]["chosen_minus_equal"],gaps[0]/2)
        near(volatility[s]["draw_gap"],abs(mean(gaps)))
        near(volatility[s]["flips_vs_original"],sum(g*gaps[0]<0 for g in gaps[1:]))
        near(volatility[s]["ss_total"],sum(float(volatility[s][k]) for k in ("ss_draw","ss_member","ss_interaction")))
        row.update(ivr_margin_over_N=(score["gains"][pick]-score["gains"][other])/score["gains"]["N"],
                   strict_wins=sum(v<0 for v in gaps),flips_vs_m0=volatility[s]["flips_vs_original"],
                   flips_mean_vs_m0=int(gaps[0]*mean(gaps)<0),chosen_minus_equal=mean(gaps)/2,
                   chosen_minus_oracle=max(mean(gaps),0),extra_oracle_gap=r["oracle_gap"])
        for label in ("N","S"):
            diff=mean(record[pick,m][ERR]-record[label,m][ERR] for m in range(3))
            near(r[f"chosen_minus_{label}"],diff)
            row[f"chosen_minus_{label}"]=diff
        rows.append(row)
    for result in table("summary"):
        view,contrast=result["view"],result["contrast"]
        omit=result["omit"]
        values=[float(aggregates[s,view][contrast]) for s in SEEDS if str(s)!=omit and aggregates[s,view][contrast]]
        check(len(values)==int(result["n"]) and int(result["planned"])==5-int(bool(omit)),"wrong denominator")
        if values:
            near(result["mean"],mean(values))
            near(result["median"],median(values))
            near(result["worst_loss"],max(0,max(values)))
            near(result["improved"],sum(v<0 for v in values))
    new=[r for r in table("cost") if r["kind"]=="new"]
    check(attempts==cost["new_fits"]==len(new)<=20 and all(cost[k]==0 for k in (
        "api_calls","gradient_banks","test_truth_access_count")),"wrong costs")
    near(cost["training_seconds"],sum(float(r["training_seconds"]) for r in new))
    near(cost["train_validation_checkpoint_seconds"],sum(float(r["fit_seconds"]) for r in new))
    if strict:
        check(cost["unresolved"]==0,"incomplete training intent")
    write("stability",rows)
    completed=[r for r in rows if r["complete"]]
    pooled=[]
    for view in ("member0","additional","three"):
        valid=[aggregates[s,view] for s in SEEDS if aggregates[s,view]["paired"]=="True"]
        for key in ("a","b","chosen","equal","oracle","member_oracle","oracle_gap","N","S"):
            vals=[float(r[key]) for r in valid]
            pooled.append(dict(view=view,metric=key,n=len(vals),
                               mean=mean(vals) if vals else None,median=median(vals) if vals else None))
    for key in ("draw_gap","between_draw_sd","pooled_training_sd","paired_delta_sd",
                "ss_draw","ss_member","ss_interaction"):
        valid=[volatility[r["seed"]] for r in completed]
        if key.startswith("ss_"):
            vals=[float(r[key])/float(r["ss_total"]) for r in valid if float(r["ss_total"])>0]
        else:
            vals=[float(r[key]) for r in valid]
        pooled.append(dict(view="three",metric=key+("_fraction" if key.startswith("ss_") else ""),n=len(vals),
                           mean=mean(vals) if vals else None,median=median(vals) if vals else None))
    write("rollup",pooled)
    print("PASS public source bindings, 15 planned member pairs, conditional oracle, signs,")
    print("     contributions of training and proposal, all paired and leave-one-seed summaries")
    print("completed",sum(x["complete"] for x in rows),"/5; new fits",attempts,"/20; strict",strict)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--strict",action="store_true")
    run(p.parse_args().strict)
