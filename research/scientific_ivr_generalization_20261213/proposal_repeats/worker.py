"""Incremental CPU binding and one externally scheduled GPU lease for accepted Sol batches."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
from time import perf_counter,time
from unittest.mock import patch

from threadpoolctl import threadpool_limits

from binding import EVIDENCE,WORK,device_lock,old,qualify,qualify_seed,smoke
from rules import (ARMS,BRIDGE,ERR,FIXED,GPU,ROOT,SEEDS,check,read,recovery,sha,validate_row)


def sealed(path, data):
    old.once(path,data)
    check(read(path)==data,"receipt changed")


def run_contract(packages):
    return dict(inputs=sha(ROOT/"inputs.json"),protocol=sha(ROOT/"CONTRACT.md"),
                code={f:sha(ROOT/f) for f in ("binding.py","rules.py","run.sh","worker.py")},
                packages=packages,devices=list(GPU),bridges=list(BRIDGE),
                members=[1,2],maximum_new_fits=20,api_calls=0,gradient_banks=0,
                test_truth_access_count=0,unlabeled_truth_count=0)


def files(seed,arm,m):
    folder=EVIDENCE/f"seed_{seed}"/arm/f"member_{m}"
    return folder/"intent.json",folder/"result.json",WORK/f"seed_{seed}"/arm/f"member_{m}/model"


def inspect(ctx, obj, refs, m, slot=None):
    """An existing complete fit is replayed only with the optimizer disabled."""
    train,y,_,base=obj
    seed,arm=base["seed"],base["arm"]
    intent,result,runtime=files(seed,arm,m)
    state=recovery(intent.exists(),result.exists(),old.cuda.fit_recovery_status(runtime))
    method="fixed_repeat_sol_pair_"+arm
    if state=="verify":
        slot=read(intent)["slot"]
    check(slot in (0,1), "missing authorized slot")
    request=dict(**base,member=m,method=method,slot=slot,gpu=GPU[slot],bridge=BRIDGE[slot],
                 member0_ref=sha(intent.parent.parent/"member0.json"),training_sha=old.stable(ctx.training_config(m)),
                 initialization_seed=old.seq.initialization_seed(seed,m),run_sha=sha(EVIDENCE/"run.json"))
    if state=="new":
        check(len(list(EVIDENCE.glob("seed_*/*/member_*/intent.json")))<20,"repeat budget exhausted")
        sealed(intent,request)
        fit=old.refit(ctx,train,y,365,arm,m,runtime,method)
    else:
        check(read(intent)==request, "cache intent changed")
        with patch.object(old.runner,"train_source",side_effect=AssertionError("refit forbidden")):
            fit=old.refit(ctx,train,y,365,arm,m,runtime,method)
    check(old.cuda.fit_recovery_status(runtime)=="complete", "incomplete fit")
    value=old.metric(ctx,runtime,fit)
    row=old.record(ctx,base,m,fit,value,GPU[slot],"new")
    validate_row(row,seed,arm,m,refs["S",m])
    ref=read(intent.parent.parent/"member0.json")["row"]
    check(all(row[k]==ref[k] for k in FIXED), "repeat changed frozen order")
    audit=read(runtime/"fit_audit.json")
    timing=read(runtime/"timing.json")
    progress=read(runtime/"training_progress.json")
    with (runtime/"history.csv").open() as f:
        history=list(csv.DictReader(f))
    losses=[float(v["validation_selection_score"]) for v in history]
    check(audit["test_graph_label_state"]=="zero_sentinel"
          and audit["initialization_hash"]==row["initialization_hash"]
          and audit["fit_contract_hash"]==row["fit_contract_hash"]
          and audit["checkpoint_sha256"]==row["checkpoint_sha256"]
          and audit["training_seconds"]==row["training_seconds"]
          and progress["training_seed"]==row["training_seed"]
          and timing["first_parameter_max_abs_update"]>0 and timing["peak_allocated_cuda_bytes"]>0
          and len(history)==audit["epochs_run"]==timing["epochs"]==row["epochs"]
          and all(old.np.isfinite(losses)) and abs(min(losses)-value[ERR])<2e-7
          and int(history[losses.index(min(losses))]["epoch"])==fit["best_epoch"]==timing["best_epoch"],
          "invalid runtime or earliest minimum checkpoint")
    row.update(intent_sha256=sha(intent),audit_sha256=sha(runtime/"fit_audit.json"),prediction=fit["prediction_sha256"],
               history_sha256=sha(runtime/"history.csv"),timing_sha256=sha(runtime/"timing.json"),
               fit_seconds=timing["training_validation_checkpoint_seconds"],
               peak_allocated_cuda_bytes=timing["peak_allocated_cuda_bytes"])
    sealed(result,row)
    print(seed,arm,m,"SEALED" if state=="new" else "VERIFIED_CACHE",sha(result),flush=True)
    return row


def group(seed,accepted,aliases,results):
    if any((aliases.get(k,k),m) not in results for k in accepted for m in (1,2)):
        return
    summary=dict(seed=seed,score_sha256=sha(EVIDENCE/f"seed_{seed}/score.json"),
                 accepted=accepted,aliases=aliases,run_sha=sha(EVIDENCE/"run.json"),
                 members={f"{a}{m}":sha(files(seed,a,m)[1]) for a,m in sorted(results)})
    sealed(EVIDENCE/f"seed_{seed}/group.json",summary)
    print(seed,"CLOSED",len(results),"new member tasks in this group",flush=True)


def process(seed,args,lock,legacy,packages):
    bound=qualify_seed(seed,lock,packages,sealed)
    if bound is None:
        return
    ctx,objects,refs,accepted,aliases=bound
    pending,results=[],{}
    for m in (1,2):
        for arm,obj in objects.items():
            intent,result,runtime=files(seed,arm,m)
            state=recovery(intent.exists(),result.exists(),old.cuda.fit_recovery_status(runtime))
            if state=="verify":
                results[arm,m]=inspect(ctx,obj,refs,m)
            else:
                pending.append((arm,m))
    print(seed,"PENDING_MEMBERS",pending,flush=True)
    if args.mode!="fit" or not pending:
        group(seed,accepted,aliases,results)
        return
    if seed!=157:
        pilot=EVIDENCE/"seed_157/group.json"
        check(pilot.is_file() and read(pilot)["run_sha"]==sha(EVIDENCE/"run.json"),
              "157 pilot or terminal unavailability not resolved")
    gpu=GPU[args.slot]
    check(old.cuda.bind_cuda_before_runtime(args.slot)==gpu and os.environ.get("CUDA_VISIBLE_DEVICES")==gpu,
          "actual device not qualified")
    with old.short.physical_lease(device_lock(args.slot),gpu):
        device=legacy.configure_device()
        old.cuda.verified_cuda_uuid(device,gpu)
        with legacy.cuda_adapter(device):
            for arm,m in pending[:args.limit]:
                if (ROOT/"PAUSE").exists() or time()+150>args.deadline:
                    print(seed,"PAUSED before",arm,m,flush=True)
                    break
                results[arm,m]=inspect(ctx,objects[arm],refs,m,args.slot)
    group(seed,accepted,aliases,results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("smoke","verify","fit"))
    p.add_argument("seed",nargs="?",default="all",choices=["all",*map(str,SEEDS)])
    p.add_argument("slot",type=int,nargs="?",choices=(0,1))
    p.add_argument("--limit",type=int,choices=(1,2,3,4),default=4)
    p.add_argument("--deadline",type=int,default=int(time())+3600)
    args=p.parse_args()
    if args.mode=="fit":
        check(args.seed!="all" and args.slot is not None, "one seed and one slot per GPU lease")
    else:
        check(os.environ["CUDA_VISIBLE_DEVICES"]=="" and args.slot is None, "CPU mode")
    started=perf_counter()
    with (ROOT/".worker.lock").open("a") as f,threadpool_limits(2), \
         patch.object(old.cuda,"current_gradient_bank",side_effect=AssertionError("new gradients forbidden")):
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock,legacy,packages=qualify()
        contract=run_contract(packages)
        if args.mode=="smoke":
            with patch.object(old.runner,"train_source",side_effect=AssertionError("CPU smoke only")):
                for s in SEEDS:
                    smoke(s)
            sealed(EVIDENCE/"run.json",contract)
        else:
            check(read(EVIDENCE/"run.json")==contract, "CPU qualification missing or changed")
            for seed in (SEEDS if args.seed=="all" else (int(args.seed),)):
                if args.mode=="verify":
                    with patch.object(old.runner,"train_source",side_effect=AssertionError("verification only")):
                        process(seed,args,lock,legacy,packages)
                else:
                    process(seed,args,lock,legacy,packages)
    print("PASS",args.mode,round(perf_counter()-started,3),"seconds",flush=True)


if __name__=="__main__":
    main()
