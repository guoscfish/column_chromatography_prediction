"""Run only predeclared, frozen member repeats on physical EIAS slot zero."""
import argparse
import fcntl
import os
import sys
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits
from repeat import (
    CASES, GPU, GROUPS, HERE, OUTPUT, PARITY, SEEDS, SOURCE,
    batch, check, context, cuda, hist, metric, once, orig, read, record,
    refit, seq, sha, short, stable,
)


def existing():
    controls = read(OUTPUT/"controls.json")
    check(controls["manifest"]==sha(HERE/"manifest.json") and controls["contract"]==sha(HERE/"CONTRACT.md"),
          "Smoke check no longer matches the controls")
    manifest = {(r["seed"],r["target"],r["arm"],r["member"]): r for r in controls["rows"]}
    expected = {(s,t,a,0) for s,t,a in CASES} | {(s,365,"N",m) for s in [157,2357] for m in [1,2]}
    check(set(manifest)==expected and len(controls["rows"])==59,"Unexpected controls")
    return manifest


def check_group(rows,arms):
    check(len(rows)==len(arms)*3,"Incomplete group")
    for m in range(3):
        same=[r for r in rows if r["member"]==m]
        check(sorted(r["arm"] for r in same)==sorted(arms)
              and len({(r["initialization_hash"],r["initialization"],r["training_seed"],r["context"])
                       for r in same})==1,"Member alignment failed")
    for arm in arms:
        same=[r for r in rows if r["arm"]==arm]
        check(len({(r["L"],r["U"],r["fit0_sha256"]) for r in same})==1
              and len({r["initialization_hash"] for r in same})==len({r["training_seed"] for r in same})==3,
              "Independent members or frozen order mismatch")


def one(ctx,obj,m):
    train,y,_,base = obj
    seed,target,arm=ctx.seed,base["target"],base["arm"]
    check((seed,target,arm) in CASES and m in (1,2),"Unexpected fit")
    path=OUTPUT/f"fits/L{target}/seed_{seed}/{arm}/member_{m}"
    runtime=path/"model"
    intent=path/"intent.json"
    final=path/"result.json"
    method=f"fixed_repeat_{arm}"
    request=dict(**base,member=m,method=method,training_sha=stable(ctx.training_config(m)),gpu=GPU,
                 initialization_seed=seq.initialization_seed(seed,m),run_sha=sha(OUTPUT/"run.json"))
    status=cuda.fit_recovery_status(runtime)
    check(status!="partial","Partial training requires separate review")
    if intent.exists():
        check(read(intent)==request and status=="complete","Unresolved intent, no automatic retry")
    else:
        check(status=="unstarted" and not final.exists(),"Unbound model or receipt")
        check(sum(1 for _ in (OUTPUT/"fits").glob("L*/seed_*/*/member_*/intent.json"))<106,
              "All new fit slots have been used")
        once(intent,request)
    # A complete cache is revalidated by the unchanged fit contract. A partial attempt never auto-refits.
    start=perf_counter()
    fit=refit(ctx,train,y,target,arm,m,runtime,method)
    value=metric(ctx,runtime,fit)
    check(read(runtime/"training_progress.json")["training_seed"]==ctx.training_config(m)["seed"]
          and cuda.fit_recovery_status(runtime)=="complete","Training member mismatch")
    row=record(ctx,base,m,fit,value,GPU,"new")
    row.update(intent=sha(intent),audit=sha(runtime/"fit_audit.json"),prediction=fit["prediction_sha256"])
    if final.exists():
        check(read(final)==row,"Existing repeat changed")
    else:
        once(final,row)
    print("SEALED",seed,target,arm,m,round(value["combined_normalized_rmse"],7),status,round(perf_counter()-start,2))


def run_group(controls,seed,target):
    destination=OUTPUT/f"groups/L{target}/seed_{seed}.json"
    if seed!=157:
        check((destination.parent/"seed_157.json").is_file(),f"Missing L{target} pilot")
    ctx=context(seed)
    cases=batch(ctx,target)
    arms=GROUPS[target]
    for arm,(_,_,_,base) in cases.items():
        control=controls[seed,target,arm,0]
        check(all(control[k]==v for k,v in base.items()),"Controls changed after smoke")
    for m in (1,2):
        for arm in arms:
            if (seed,target,arm,m) not in controls:
                if (HERE/"PAUSE").is_file():
                    print("Paused before",seed,target,arm,m)
                    sys.exit(75)
                one(ctx,cases[arm],m)
    rows=[]
    for m in (0,1,2):
        for arm in arms:
            key=(seed,target,arm,m)
            if key in controls:
                rows.append(controls[key])
            else:
                rows.append(read(OUTPUT/f"fits/L{target}/seed_{seed}/{arm}/member_{m}/result.json"))
    check_group(rows,arms)
    once(destination,dict(seed=seed,target=target,rows=rows,run_sha=sha(OUTPUT/"run.json")))
    print("PASS GROUP",seed,target,len(rows))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["pilot","continue"])
    args=parser.parse_args()
    check(cuda.bind_cuda_before_runtime(0)==GPU and os.environ.get("CUDA_VISIBLE_DEVICES")==GPU,
          "EIAS 0 only")
    lease=Path(os.environ["FORMAL"])/"physical_gpu_leases"/GPU
    lock,=lease.glob("physical-gpu-*.lock")
    check(lock.name=="physical-gpu-0.lock" and lock.is_file(),"Unexpected GPU lock")
    controls=existing()
    orig.check_inputs()
    hist.v3.verify_frozen_config(read(Path(os.environ["STAGE"])/"queue_contract.json"))
    legacy=cuda.legacy_adapter()
    _,packages=legacy.frozen_inputs()
    short.admitted_device(SOURCE,packages,GPU,PARITY)
    with (HERE/".worker.lock").open("a") as local, threadpool_limits(2):
        fcntl.flock(local,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with short.physical_lease(lock,GPU):
            device=legacy.configure_device()
            cuda.verified_cuda_uuid(device,GPU)
            once(OUTPUT/"run.json",dict(gpu=GPU,parity=sha(PARITY),packages=packages,
                ordering=SEEDS,controls=sha(OUTPUT/"controls.json"),code={k:sha(HERE/k) for k in ("repeat.py","fit.py")},
                max_new_fits=106,member0=55,reused_task_e=4,api=0,test_truth_access_count=0))
            with legacy.cuda_adapter(device):
                if args.mode=="pilot":
                    run_group(controls,157,365)
                    return
                check((OUTPUT/"groups/L365/seed_157.json").is_file(),"Pilot has not passed")
                for target in GROUPS:
                    for seed in SEEDS:
                        run_group(controls,seed,target)
            once(OUTPUT/"complete.json",dict(run_sha=sha(OUTPUT/"run.json"),new_fits=106,
                groups={str(f.relative_to(OUTPUT)):sha(f) for f in sorted((OUTPUT/"groups").glob("L*/*.json"))}))


if __name__=="__main__":
    main()
