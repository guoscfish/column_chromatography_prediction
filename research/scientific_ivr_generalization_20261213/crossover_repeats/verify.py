"""CPU re-open every member through a copied fit contract. Never modify the actual fit."""
import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from threadpoolctl import threadpool_limits
from .worker import HOME,OUT,old,previous,check,read,sha,qualify,registry,contract,controls,SEEDS,TARGETS,ARMS,GPU


def repeat(ctx,target,arm,m,case,record):
    train,y,_,base=case
    path=OUT/f"fits/L{target}/seed_{ctx.seed}/{arm}/member_{m}"
    request=read(path/"intent.json")
    expected=dict(**base,member=m,method=f"fixed_repeat_{arm}",training_sha=old.stable(ctx.training_config(m)),gpu=GPU,
                  initialization_seed=old.seq.initialization_seed(ctx.seed,m),run_sha=sha(OUT/"run.json"))
    check(request==expected and record==read(path/"result.json"),"member request or group record changed")
    src=path/"model"
    check(old.cuda.fit_recovery_status(src)=="complete","incomplete fit")
    with TemporaryDirectory(dir=HOME) as tmp:
        work=Path(tmp)/"copy"
        shutil.copytree(src,work)
        fit=old.refit(ctx,train,y,target,arm,m,work,request["method"])
        metrics=old.metric(ctx,work,fit)
        row=old.record(ctx,base,m,fit,metrics,GPU,"new")
        row.update(intent=sha(path/"intent.json"),audit=sha(src/"fit_audit.json"),prediction=fit["prediction_sha256"])
        check(record==row and read(src/"training_progress.json")["training_seed"]==row["training_seed"]
              and row["checkpoint_sha256"]==sha(src/"best.pt") and row["prediction"]==sha(src/"predictions.csv.gz"),
              "CPU cache replay mismatch")
    return sha(path/"result.json")


def verify(seeds):
    _,packages=qualify()
    meta=contract(packages)
    check(meta==read(OUT/"run.json"),"modified run")
    ctrl={(r["seed"],r["target"],r["arm"]):r for r in read(OUT/"controls.json")["rows"]}
    rows=[]
    hashes={}
    with registry(),patch.object(old.runner,"train_source",side_effect=AssertionError("CPU replay only")):
        for seed in seeds:
            ctx=old.context(seed)
            for t in TARGETS:
                cases,base=controls(ctx,t)
                file=OUT/f"groups/L{t}/seed_{seed}.json"
                group=read(file)
                check(group["run_sha"]==sha(OUT/"run.json") and group["target"]==t and group["seed"]==seed,
                      "unbound group")
                previous.check_group(group["rows"],ARMS)
                paired={(r["arm"],r["member"]):r for r in group["rows"]}
                check(len(paired)==6,"incomplete group")
                for a in ARMS:
                    check(base[a]==ctrl[seed,t,a]==paired[a,0],"member 0 changed")
                    rows.append(base[a])
                    for m in (1,2):
                        hashes[f"{seed}_{t}_{a}_{m}"]=repeat(ctx,t,a,m,cases[a],paired[a,m])
                        rows.append(paired[a,m])
    check(len(rows)==12*len(seeds) and len(set(hashes.values()))==8*len(seeds),"duplicate or missing members")
    if len(seeds)==5:
        for name in ("intent.json","result.json","model/fit_audit.json"):
            check(len(list(OUT.glob("fits/L*/seed_*/*/member_*/"+name)))==40,"fit cap drift")
    return dict(status="PASS",rows=rows,result_hashes=hashes,run=meta,cache_replays=len(hashes))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="","CPU only")
    start=perf_counter()
    with threadpool_limits(2):
        result=verify((157,) if args.pilot else SEEDS)
    result["wall_seconds"]=perf_counter()-start
    print(json.dumps(result,allow_nan=False,sort_keys=True))


if __name__=="__main__":
    main()
