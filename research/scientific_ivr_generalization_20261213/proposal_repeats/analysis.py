"""Offline paired summaries. Preserves missing proposals and missing technical repeats."""
import csv
import json
from math import isclose, sqrt
from statistics import mean,median,stdev,variance

from rules import (ARMS,BRIDGE,DEV,ERR,FIXED,GPU,OLD,PAIR,ROOT,SEEDS,ZERO,check,
                   controls,fixed_inputs,member0_check,read,score_check,sha,validate_row)

PUB=ROOT/"evidence"
OUT=ROOT/"results"
VIEWS={"member0":(0,),"additional":(1,2),"three":(0,1,2)}
PAIRS=(("chosen","equal"),("chosen","oracle"),("oracle","equal"),("chosen","a"),("chosen","b"),
       *((x,y) for x in ("a","b","equal","chosen","oracle") for y in ("N","S")))
BOTH=(*ARMS,"S","N")


def write(name,rows):
    with (OUT/f"{name}.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def manifest():
    lock=fixed_inputs(OLD/"receipts")
    run=read(PUB/"run.json")
    check(run["inputs"]==sha(ROOT/"inputs.json") and run["protocol"]==lock["protocol"]
          and run["maximum_new_fits"]==20 and run["members"]==[1,2]
          and run["devices"]==list(GPU) and run["bridges"]==list(BRIDGE)
          and all(run[k]==0 for k in ZERO)
          and all(sha(ROOT/path)==d for path,d in run["code"].items()),"repeat qualification drift")
    return lock


def ingest(seed,lock):
    history=controls(OLD/"receipts",seed)
    score=None
    records=dict(history)
    folder=PUB/f"seed_{seed}"
    scorefile=folder/"score.json"
    accepted=[]
    if scorefile.is_file():
        score=read(scorefile)
        accepted=score_check(seed,score,lock,history["S",0])
        copy=PAIR/f"scores/{seed}.json"
        check(not copy.is_file() or sha(copy)==sha(scorefile),"primary score mismatch")
    status=[]
    aliases={}
    refs={}
    for arm in ARMS:
        d=folder/arm
        mark=d/"member0.json"
        state="WAITING_SCORE" if score is None else (
            "WAITING_MEMBER_0" if arm in accepted else "SCIENTIFIC_REJECTED")
        if mark.exists():
            check(arm in accepted,"unqualified proposal in repeat output")
            data=read(mark)
            row=data["row"]
            meta=score["arms"][arm]
            canonical="a" if arm=="b" and meta["batch_sha256"]==score["arms"]["a"].get("batch_sha256") else arm
            validate_row(row,seed,arm,0,history["S",0])
            check(data["canonical"]==canonical and row["batch"]==meta["batch_sha256"]
                  and row["L"]==meta["target_labeled_sha256"] and row["kind"]=="member0"
                  and data["score_sha256"]==sha(scorefile),"detached control")
            summary=PAIR/f"receipts/{seed}-{arm}.json"
            if summary.exists():
                primary=read(summary)
                check(sha(summary)==data["summary_sha256"]
                      and member0_check(seed,arm,primary,score,sha(scorefile))==canonical
                      and primary["checkpoint_sha256"]==row["member0_sha256"]
                      and primary["fit_receipt_sha256"]==row["fit0_sha256"]
                      and primary["pool_ids_hash"]==row["U"]
                      and all(primary["development"][k]==row[k] for k in DEV),"member 0 reference mismatch")
            records[arm,0]=row
            if canonical!=arm:
                aliases[arm]=canonical
                check((canonical,0) in records and dict(records[canonical,0],arm=arm)==row,"wrong alias")
            state="VERIFIED_MEMBER_0"
        for m in (1,2):
            dest=d/f"member_{m}"
            path=dest/"result.json"
            intent=dest/"intent.json"
            if arm in aliases:
                check(not path.exists() and not intent.exists(),"duplicate training")
                other=aliases[arm],m
                if other in records:
                    records[arm,m]=dict(records[other],arm=arm,kind="alias",training_seconds=0,fit_seconds=0)
            elif path.exists():
                check(mark.is_file(),"repeat without accepted control")
                r=read(path)
                validate_row(r,seed,arm,m,history["S",m])
                i=read(intent)
                check(r["intent_sha256"]==sha(intent) and i["member0_ref"]==sha(mark)
                      and i["run_sha"]==sha(PUB/"run.json") and i["member"]==m and i["slot"] in (0,1)
                      and i["initialization_seed"]==r["initialization"] and r["kind"]=="new"
                      and i["gpu"]==r["gpu"]==GPU[i["slot"]] and i["bridge"]==BRIDGE[i["slot"]]
                      and all(r[k]==records[arm,0][k]==i[k] for k in FIXED)
                      and r["fit_seconds"]>0 and r["training_seconds"]>0,"unmatched repeat")
                records[arm,m]=r
                refs[f"{arm}{m}"]=sha(path)
            elif intent.exists():
                check(mark.exists() and read(intent)["member0_ref"]==sha(mark),"unbound pending intent")
                state="PENDING_OR_INTERRUPTED"
        if (arm,0) in records and all((arm,m) in records for m in (1,2)):
            state="REUSED_IDENTICAL_ORDER" if arm in aliases else "COMPLETE"
        status.append(dict(seed=seed,arm=arm,status=state,
                           member0=int((arm,0) in records),member1=int((arm,1) in records),
                           member2=int((arm,2) in records),primary_public_copy=(PAIR/f"receipts/{seed}-{arm}.json").is_file()))
    group=folder/"group.json"
    if group.exists():
        expected=dict(seed=seed,score_sha256=sha(scorefile),accepted=accepted,aliases=aliases,
                      run_sha=sha(PUB/"run.json"),members=refs)
        check(read(group)==expected and all((k,m) in records for k in accepted for m in range(3)),
              "group receipt incomplete")
    return score,records,status


def contrast(x,left,right):
    return x[left]-x[right] if x.get(left) is not None and x.get(right) is not None else None


def evaluate(rows,winner,members):
    x={a:(mean(rows[a,m] for m in members) if all((a,m) in rows for m in members) else None) for a in BOTH}
    ready=all(x[k] is not None for k in ARMS)
    check(not ready or winner in ARMS,"unsealed selection")
    x.update(equal=None,chosen=None,oracle=None,member_oracle=None,oracle_gap=None,correct=None)
    if ready:
        x.update(equal=(x["a"]+x["b"])/2, chosen=x[winner],oracle=min(x["a"],x["b"]),
                 member_oracle=mean(min(rows["a",m],rows["b",m]) for m in members))
        x["oracle_gap"]=x["oracle"]-x["member_oracle"]
        x["correct"]=int(x[winner]<max(x["a"],x["b"]))
        check(x["oracle_gap"]>=-1e-12,"invalid oracle ordering")
    return dict(paired=ready,winner=winner,**x,**{f"{a}_minus_{b}":contrast(x,a,b) for a,b in PAIRS})


def dispersion(seed,rows):
    # A balanced two-by-three table. No claim of population variance components.
    keys=("a_mean","b_mean","draw_gap","between_draw_sd","sd_a","sd_b","pooled_training_sd",
          "paired_delta_sd","min_delta","max_delta","flips_vs_original","both_signs",
          "ss_draw","ss_member","ss_interaction","ss_total")
    r=dict(seed=seed,complete=False,**dict.fromkeys(keys))
    if not all((a,m) in rows for a in ARMS for m in range(3)):
        return r
    a,b=([rows[k,m] for m in range(3)] for k in ARMS)
    differences=[x-y for x,y in zip(a,b)]
    block=[(x+y)/2 for x,y in zip(a,b)]
    center=mean(block)
    arm_ss=3*sum((mean(xs)-center)**2 for xs in (a,b))
    member_ss=2*sum((x-center)**2 for x in block)
    interaction=sum((x-mean(xs)-block[i]+center)**2 for xs in (a,b) for i,x in enumerate(xs))
    total=sum((x-center)**2 for x in a+b)
    check(isclose(total,arm_ss+member_ss+interaction,abs_tol=1e-12),"variance decomposition error")
    r.update(complete=True,a_mean=mean(a),b_mean=mean(b),draw_gap=abs(mean(a)-mean(b)),
             between_draw_sd=stdev([mean(a),mean(b)]),sd_a=stdev(a),sd_b=stdev(b),
             pooled_training_sd=sqrt((variance(a)+variance(b))/2),paired_delta_sd=stdev(differences),
             min_delta=min(differences),max_delta=max(differences),
             flips_vs_original=sum(d*differences[0]<0 for d in differences[1:]),
             both_signs=min(differences)<0<max(differences),ss_draw=arm_ss,ss_member=member_ss,
             ss_interaction=interaction,ss_total=total)
    return r


def summary(pairs):
    output=[]
    for group in VIEWS:
        for left,right in PAIRS:
            column=f"{left}_minus_{right}"
            for omit in (None,*SEEDS):
                vals={r["seed"]:r[column] for r in pairs if r["view"]==group
                      and r["seed"]!=omit and r[column] is not None}
                n=len(vals)
                output.append(dict(view=group,contrast=column,omit=omit,planned=5-int(omit is not None),n=n,
                                   mean=mean(vals.values()) if n else None,median=median(vals.values()) if n else None,
                                   improved=sum(x<0 for x in vals.values()) if n else None,
                                   tied=sum(x==0 for x in vals.values()) if n else None,
                                   worst_signed=max(vals.values()) if n else None,
                                   worst_seed=max(vals,key=vals.get) if n else None,
                                   worst_loss=max(0,max(vals.values())) if n else None))
    return output


def main():
    lock=manifest()
    OUT.mkdir(exist_ok=True)
    status,measurements,pairs,by_member,variation,cost=[],[],[],[],[],[]
    for seed in SEEDS:
        score,records,availability=ingest(seed,lock)
        status.extend(availability)
        winner=score["selected"] if score else None
        values={key:r[ERR] for key,r in records.items()}
        for k in BOTH:
            for m in range(3):
                r=records.get((k,m),{})
                measurements.append(dict(seed=seed,arm=k,member=m,kind=r.get("kind","missing"),
                    gain=score["gains"].get(k) if score else None,
                    **{name:r.get(name) for name in (*DEV,"batch","initialization_hash","training_seed","checkpoint_sha256")}))
                if k in ARMS and m:
                    cost.append(dict(seed=seed,arm=k,member=m,kind=r.get("kind","missing"),gpu=r.get("gpu"),
                         fit_seconds=r.get("fit_seconds"),training_seconds=r.get("training_seconds"),
                         peak_bytes=r.get("peak_allocated_cuda_bytes")))
        for group,members in VIEWS.items():
            pairs.append(dict(seed=seed,view=group,**evaluate(values,winner,members)))
        for m in range(3):
            by_member.append(dict(seed=seed,member=m,**evaluate(values,winner,[m])))
        variation.append(dispersion(seed,values))
    write("status",status)
    write("measurements",measurements)
    write("seed_means",pairs)
    write("member_pairs",by_member)
    write("summary",summary(pairs))
    write("dispersion",variation)
    write("cost",cost)
    new=[r for r in cost if r["kind"]=="new"]
    intent_count=len(list(PUB.glob("seed_*/*/member_*/intent.json")))
    results=len(list(PUB.glob("seed_*/*/member_*/result.json")))
    check(len(new)==results<=intent_count<=20,"fit count mismatch")
    info=dict(planned_seeds=5,paired_member0=sum(x["paired"] for x in pairs if x["view"]=="member0"),
              paired_three=sum(x["paired"] for x in pairs if x["view"]=="three"),
              intents=intent_count,new_fits=len(new),unresolved=intent_count-len(new),
              training_seconds=sum(x["training_seconds"] for x in new),
              train_validation_checkpoint_seconds=sum(x["fit_seconds"] for x in new),
              gradient_banks=0,api_calls=0,test_truth_access_count=0)
    (OUT/"cost.json").write_text(json.dumps(info,indent=2,sort_keys=True)+"\n")
    print(json.dumps(info,sort_keys=True))


if __name__=="__main__":
    main()
