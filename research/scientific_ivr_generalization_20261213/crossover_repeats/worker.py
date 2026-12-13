"""Strictly replay frozen historic selections and the original overnight member implementation."""
from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import fit as previous
import repeat as old
from threadpoolctl import threadpool_limits

sha,read,check,once=old.sha,old.read,old.check,old.once
GPU,PARITY,cuda=old.GPU,old.PARITY,old.cuda
HERE=Path(__file__).resolve().parent
HOME=old.G/"scientific_ivr_generalization_20261213/crossover_repeats"
OUT=HOME/"output"
ARCHIVE=old.OUTPUT
SEEDS=(157,887,2357,6101,12203)
TARGETS=(429,397)
ARMS=("S","N")
CASES={(r["seed"],r["target"],r["arm"]):r for r in read(HERE/"manifest.json")["cases"]}


def qualify():
    old.orig.check_inputs()
    old.hist.v3.verify_frozen_config(read(Path(os.environ["STAGE"])/"queue_contract.json"))
    legacy=cuda.legacy_adapter()
    _,packages=legacy.frozen_inputs()
    old.short.admitted_device(old.SOURCE,packages,GPU,PARITY)
    check(GPU=="GPU-8e00723b-d322-e0a4-6409-bfadc77bd4d6" and
          sha(PARITY)=="765814af39a51ca9e8c9e8f3217e39f834cf498cd096208465d0c14ffbc588fa",
          "bad EIAS bridge")
    check(sha(Path(old.__file__))=="02dc50bcc5ad95277ba2675982b4069e0e9cb9f80e59efdb606c764cf2579d00"
          and sha(Path(previous.__file__))=="9e1dbee6968c2baac9e6fd3e1f2d07430688961c8c7a48f9c3a065b8c8f508b8",
          "changed repeat implementation")
    check(sha(HERE/"manifest.json")=="80ff7b65552b1fa718cd4de1784c087e976987739a8dd0f616b694e702d482e8"
          and read(HERE/"manifest.json")["contract_sha256"]==sha(HERE/"CONTRACT.md"),"manifest changed")
    check(set(CASES)=={(s,t,a) for s in SEEDS for t in TARGETS for a in ARMS},"invalid registry")
    return legacy,packages


def source(seed,target,arm):
    return old.G/CASES[seed,target,arm]["source"]


@contextmanager
def registry():
    # Redirect the old implementation within this Python process only.
    with patch.multiple(old,CASES=CASES,GROUPS={t:ARMS for t in TARGETS},OUTPUT=OUT,source=source), \
         patch.multiple(previous,CASES=CASES,OUTPUT=OUT), \
         patch.object(cuda,"current_gradient_bank",side_effect=AssertionError("gradient extraction disabled")):
        yield


def positive_control(ctx):
    node=old.source(157,365,"S")
    train,y,_,base=old.load(ctx,365,"S")
    for m in (1,2):
        path=ARCHIVE/f"fits/L365/seed_157/S/member_{m}"
        row=read(path/"result.json")
        check(row["batch"]==base["batch"] and row["intent"]==sha(path/"intent.json"),"unbound positive control")
        with TemporaryDirectory(dir=HOME) as t:
            copy=Path(t)/"model"
            shutil.copytree(path/"model",copy)
            fit=old.refit(ctx,train,y,365,"S",m,copy,"fixed_repeat_S")
            metric=old.metric(ctx,copy,fit)
            check(row["checkpoint_sha256"]==fit["checkpoint_sha256"] and
                  row["fit_contract_hash"]==fit["fit_contract_hash"] and
                  row["initialization_hash"]==fit["initialization_hash"] and
                  abs(row[old.ERR]-metric[old.ERR])<2e-7,"copied cache replay failed")
            print("PASS historical positive control 157 S 365",m,flush=True)


def controls(ctx,target):
    cases=old.batch(ctx,target)
    records={}
    for a,(train,y,fit,base) in cases.items():
        frozen=CASES[ctx.seed,target,a]
        check(all(frozen[k]==base[k] for k in ("batch","previous_L","previous_U","source"))
              and fit["fit"]["initialization_hash"]==frozen["init_sha256"]
              and fit["validation"][old.ERR]==frozen["nrmse"],"unbound controls")
        node=source(ctx.seed,target,a)
        old.hist.v3.verify_files(node,fit["files"])
        old.orig.admission._bound_state("member0",node/"model/best.pt",fit["fit"]["checkpoint_state_hash"])
        pred=old.orig.phase_integrity.checked_array(node,fit,"validation_predictions")
        recomputed=old.point_metrics(ctx.validation_truth,pred,base["scale"])
        check(all(abs(v-fit["validation"][k])<=2e-7 for k,v in recomputed.items()),"source outcome drift")
        records[a]=old.record(ctx,base,0,fit["fit"],fit["validation"],None,"member0")
        for m in (0,1,2):
            check(old.seq.initialization_seed(ctx.seed,m)==ctx.seed+2000003+1000033*m and
                  ctx.training_config(m)["seed"]==ctx.seed+3000017+1000033*m,"unrecognized member config")
    return cases,records


def smoke():
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="","CPU only")
    start=perf_counter()
    rows=[]
    with patch.object(old.runner,"train_source",side_effect=AssertionError("no fitting during replay")):
        with patch.object(old,"OUTPUT",OUT):
            positive_control(old.context(157))
        with registry():
            for seed in SEEDS:
                ctx=old.context(seed)
                for target in TARGETS:
                    cases,records=controls(ctx,target)
                    rows.extend(records.values())
                    print("VERIFIED",seed,target,len(rows),flush=True)
    once(OUT/"controls.json",dict(rows=rows,contract=sha(HERE/"CONTRACT.md"),manifest=sha(HERE/"manifest.json"),
         program=sha(HERE/"worker.py"),new_fits=0,new_banks=0,api_calls=0,test_truth_access_count=0))
    print("PASS paired member-0 receipts and old member 1/2 positive controls",perf_counter()-start,flush=True)


def contract(packages):
    metadata=read(OUT/"controls.json")
    check(metadata["contract"]==sha(HERE/"CONTRACT.md") and metadata["manifest"]==sha(HERE/"manifest.json")
          and metadata["program"]==sha(HERE/"worker.py"),"smoke binding changed")
    for file in ("eias.json","idt.json"):
        status=read(HERE/file)
        check(status["proposed_fits"]==40 and status["counts"]["at_target"]>0 and
              not status["errors"] and not status["matches"],"inspect possible archived member")
    keys=read(HERE/"keys.json")
    check(len(keys)==40 and {(d["seed"],d["target"],d["arm"],d["member"]) for d in keys}==
          {(s,t,a,m) for s,t,a in CASES for m in (1,2)},"bad search domains")
    for item in keys:
        seed,target,arm,m=(item[k] for k in ("seed","target","arm","member"))
        fit=read(source(seed,target,arm)/"fit_receipt.json")["fit"]
        check(item["initialization_seed"]==old.seq.initialization_seed(seed,m)
              and item["train_ids_hash"]==fit["train_ids_hash"],"wrong cache lookup")
    return dict(gpu=GPU,bridge=sha(PARITY),packages=packages,maximum_fits=40,member0_reused=20,
           seeds=list(SEEDS),targets=list(TARGETS),controls=sha(OUT/"controls.json"),
           api_calls=0,gradient_banks=0,test_truth_access_count=0,
           programs={n:sha(HERE/n) for n in ("CONTRACT.md","worker.py","run.sh","manifest.json","keys.json",
                                             "scan.py","eias.json","idt.json")},
           originals={f.name:sha(f) for f in (Path(old.__file__),Path(previous.__file__))})


def group(seed,target):
    ctx=old.context(seed)
    cases,base=controls(ctx,target)
    reference={(r["seed"],r["target"],r["arm"]):r for r in read(OUT/"controls.json")["rows"]}
    check(len(reference)==20 and all(reference[seed,target,a]==base[a] for a in ARMS),"source changed since smoke")
    if seed!=157:
        pilot=read(OUT/f"groups/L{target}/seed_157.json")
        previous.check_group(pilot["rows"],ARMS)
        check(pilot["run_sha"]==sha(OUT/"run.json"),"pilot detached")
    rows=list(base.values())
    for m in (1,2):
        for a in ARMS:
            path=OUT/f"fits/L{target}/seed_{seed}/{a}/member_{m}"
            check((path/"intent.json").exists() or
                  len(list(OUT.glob("fits/L*/seed_*/*/member_*/intent.json")))<40,"new fit cap exceeded")
            previous.one(ctx,cases[a],m)
            rows.append(read(path/"result.json"))
    previous.check_group(rows,ARMS)
    once(OUT/f"groups/L{target}/seed_{seed}.json",
         dict(seed=seed,target=target,rows=rows,run_sha=sha(OUT/"run.json")))
    print("PASS GROUP",seed,target,flush=True)


def train(seed,start,legacy,packages):
    check(cuda.bind_cuda_before_runtime(0)==GPU and os.environ["CUDA_VISIBLE_DEVICES"]==GPU,
          "wrong device")
    lease=Path(os.environ["FORMAL"])/"physical_gpu_leases"/GPU
    lock=lease/"physical-gpu-0.lock"
    check(list(lease.glob("physical-gpu-*.lock"))==[lock] and lock.is_file(),"wrong lock")
    once(OUT/"run.json",contract(packages))
    with registry(),old.short.physical_lease(lock,GPU):
        t=perf_counter()
        device=legacy.configure_device()
        cuda.verified_cuda_uuid(device,GPU)
        with legacy.cuda_adapter(device):
            group(seed,start+32)
        print("LEASE_SECONDS",seed,start,perf_counter()-t,flush=True)


def main():
    parser=ArgumentParser()
    parser.add_argument("mode",choices=["smoke","check","fit"])
    parser.add_argument("--start",type=int,choices=(365,397))
    parser.add_argument("--seed",type=int,choices=SEEDS)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (HOME/".worker.lock").open("a") as lane,threadpool_limits(2):
        fcntl.flock(lane,fcntl.LOCK_EX|fcntl.LOCK_NB)
        legacy,packages=qualify()
        if args.mode=="smoke":
            smoke()
        elif args.mode=="check":
            print(json.dumps(contract(packages),sort_keys=True))
        else:
            check(args.seed in SEEDS and args.start in (365,397),"bad group")
            train(args.seed,args.start,legacy,packages)


if __name__=="__main__":
    main()
