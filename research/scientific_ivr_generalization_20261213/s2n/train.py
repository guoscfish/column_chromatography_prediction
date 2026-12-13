"""Restore the actual SSN branch. No GPU work is allowed without a sealed gate."""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
import json
import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits
from research.scientific_ivr_generalization_20261213.crossover import train as cross
from research.scientific_ivr_generalization_20261213.crossover import verify as cv
from . import guard
from .guard import START,END,SEEDS,BUDGETS,require,match

HERE=Path(__file__).resolve().parent
HOME=cross.HOME.parent/"s2n"
OUT=HOME/"results"
GPUS,BRIDGES=cross.GPUS,cross.BRIDGES
s1,orig,seq,v4,cuda=cross.s1,cross.orig,cross.seq,cross.v4,cross.cuda
read,sha,once=cross.read,cross.sha,cross.once


def environment():
    require(sha(HERE/"FOLLOWUP.md")==guard.FOLLOWUP,"gate changed")
    guard.prior.isolated(OUT,cross.TASK,cross.OUT,cross.FORMAL)
    return cross.environment()


def seal_gate(packages):
    require(os.environ["CUDA_VISIBLE_DEVICES"]=="","CPU only")
    rows=[cv.validate(s,packages) for s in SEEDS]
    require(rows[0]==read(cross.OUT/"pilot.json") and
            rows==read(HERE/"crossover_verified.json")["rows"],"SSN verification mismatch")
    criterion=guard.decision(rows)
    print(json.dumps(criterion),flush=True)
    files=["CONTRACT.md","FOLLOWUP.md","train.py","guard.py","crossover_verified.json","verify.py","run.sh","lane.sh"]
    if criterion["eligible"]:
        for host in ("eias","idt"):
            guard.check_scan(read(HERE/f"{host}.json"))
            files.append(f"{host}.json")
    digest={n:sha(HERE/n) for n in files}
    once(HOME/"gate.json",dict(**criterion,files=digest,packages=packages,
        receipts={str(r["seed"]):r["receipt"] for r in rows},
        programs={str(f):sha(f) for f in (Path(s1.__file__),Path(cross.__file__),Path(cv.__file__),
                                           Path(cross.guard.__file__),Path(guard.prior.__file__))}))


def gate(packages):
    meta=read(HOME/"gate.json")
    match(meta,packages=packages,eligible=True,followup_sha256=guard.FOLLOWUP)
    for name,digest in meta["files"].items():
        require(sha(HERE/name)==digest,"changed frozen release")
    for path,digest in meta["programs"].items():
        require(sha(Path(path))==digest,"changed imported release")
    for seed in SEEDS:
        path=cross.OUT/f"receipts/seed_{seed}_L429.json"
        require(sha(path)==meta["receipts"][str(seed)],"SSN receipt changed")
    match(meta,**guard.decision(read(HERE/"crossover_verified.json")["rows"]))
    return meta


def origin(seed,packages):
    sealed=cv.validate(seed,packages)
    root=cross.OUT/f"continuation/rounds/N-{seed}"
    node=root/"round_03"
    row=read(node/"fit_receipt.json")
    guard.check_origin(row,sealed)
    require(sha(node/"fit_receipt.json")==sealed["fit_receipt_sha256"],"changed SSN fit receipt")
    labeled,pool,valid=[s1.integrity.checked_array(node,row,key) for key in
                        ("labeled_indices","unlabeled_indices","validation_indices")]
    require((len(labeled),len(pool),len(valid))==(429,2901,416),"bad L429 support")
    return sealed,node,row,labeled,pool,valid


def admit(seed,out,packages):
    sealed,node,row,labeled,pool,valid=origin(seed,packages)
    ctx=seq.SequentialSeedContext(seed,orig.admission.formal_partition(seed),out/"contexts"/str(seed),orig.PREREG)
    require(np.array_equal(valid,ctx.roles["validation"]),"development order changed")
    source=read(node.parent/"source.json")
    match(source,training=ctx.training_config(0),target_scales=ctx.preprocessing["target_scales"],
          context_hash=orig.stable_hash(ctx.context_contract))
    acquired=ctx.ids(labeled[333:])
    require(len(acquired)==len(set(acquired))==96,"SSN history changed")
    store=ctx.new_method_store()
    store.freeze_acquisitions(acquired)
    truth=np.vstack((ctx.l0_truth,store.reveal(acquired,"after_acquisition_fit")))
    s1.verify_training(ctx,node,row,labeled,truth)
    orig.admission._bound_state("SSN",node/"model/best.pt",row["fit"]["checkpoint_state_hash"])
    once(out/f"audit/seed_{seed}.json",dict(seed=seed,status="PASS",receipt=sealed["receipt"],
         checkpoint=sealed["checkpoint_sha256"],fit_receipt=sealed["fit_receipt_sha256"],
         selection=sealed["selection_sha256"],reveal=sealed["reveal_sha256"],prior_gpu=sealed["physical_gpu_uuid"],
         training=source["training"],target_scales=source["target_scales"],ordered_L=row["labeled_ids_hash"],
         ordered_U=row["pool_ids_hash"],test_truth_access_count=0,api_requests=0,
         ivr_source_sha256={n:sha(v4.STUDY/n) for n in v4.SOURCE_FILES},contract_sha256=sha(HERE/"CONTRACT.md"),
         gate_sha256=sha(HOME/"gate.json") if out==OUT else None))
    return ctx,dict(labeled=labeled,pool=pool,fit=row["fit"],checkpoint=node/"model/best.pt",
                    origin="scientific_L397_then_current_ivr_L429",
                    source_receipt_sha256=sealed["fit_receipt_sha256"]),row


def smoke(packages,seeds):
    require(os.environ["CUDA_VISIBLE_DEVICES"]=="","CPU only")
    with TemporaryDirectory(dir=HOME) as tmp,patch.object(seq.SequentialSeedContext,"fit",side_effect=AssertionError), \
            patch.object(cuda,"current_gradient_bank",side_effect=AssertionError):
        for seed in seeds:
            ctx,adm,arch=admit(seed,Path(tmp),packages)
            for _ in range(2):
                state=v4.PairedTrajectory("current_ivr",ctx,Path(tmp)/f"branch_{seed}",cross.FORMAL/"trajectories",
                                          adm,START,{})
                before=state.fit_current()
                require(before["fit"]==arch["fit"] and before["reused_stage_a"] and state.main_fits==0 and
                        all(np.array_equal(getattr(state,k),adm[k]) for k in ("labeled","pool")),
                        "wrong restored state")
            print("PASS",seed,"SSN L429 replayed twice, no new gradients or fits",flush=True)


def verify_budget(seed,slot,target):
    require(seed in SEEDS and slot in (0,1) and target in BUDGETS[START+1:],"bad job")
    if (seed,target)!=(157,461):
        match(read(OUT/"pilot.json"),verified=True,seed=157,budget=461,
              receipt=sha(OUT/"receipts/seed_157_L461.json"))
    done=[b for b in BUDGETS[START+1:] if (OUT/f"receipts/seed_{seed}_L{b}.json").exists()]
    require(done==list(BUDGETS[START+1:BUDGETS.index(target)]),"run only the first missing B32")
    for b in done+[target]:
        f=OUT/f"intents/seed_{seed}_L{b}.json"
        if f.exists():
            match(read(f),physical_gpu_uuid=GPUS[slot],bridge_sha256=BRIDGES[slot])
        else:
            require(b==target,"missing previous intent")
    path=OUT/f"continuation/rounds/N-{seed}/round_{BUDGETS.index(target)-1:02d}"
    intent=OUT/f"intents/seed_{seed}_L{target}.json"
    if intent.exists() and not (path/"selection_receipt.json").exists():
        chk=read(path/"fit_receipt.json")["fit"]["checkpoint_sha256"]
        keys=[p for p in (OUT/"gradient_cache").glob("*.json") if read(p)["input"]["checkpoint_sha256"]==chk]
        require(len(keys)==1,"do not automatically repeat a partial gradient extraction")


def train(packages,slot,seed,target):
    gate(packages)
    gpu=GPUS[slot]
    require(cuda.bind_cuda_before_runtime(slot)==gpu,"wrong GPU")
    lease=cross.FORMAL/"physical_gpu_leases"/gpu
    lock=lease/f"physical-gpu-{slot}.lock"
    require(list(lease.glob("physical-gpu-*.lock"))==[lock] and lock.is_file(),"unexpected lock")
    bridge=Path(os.environ["R"])/"parity"/gpu/"hardware_parity.json"
    OUT.mkdir(exist_ok=True)
    with (OUT/f".seed_{seed}.lock").open("a") as lane:
        fcntl.flock(lane,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_budget(seed,slot,target)
        ctx,admitted,archived=admit(seed,OUT,packages)
        once(OUT/f"devices/seed_{seed}.json",dict(seed=seed,gpu=gpu,slot=slot,bridge=sha(bridge),
             gate=sha(HOME/"gate.json"),source_receipt_sha256=admitted["source_receipt_sha256"]))
        args=SimpleNamespace(output=OUT,target=target,seed=seed,anchor_root=cross.FORMAL/"trajectories",
                 source=cross.TASK,parity=bridge,deadline=int(time.time())+2700)
        legacy=cuda.legacy_adapter()
        with s1.short.physical_lease(lock,gpu),patch.multiple(s1,START=START,END=END,BUDGETS=BUDGETS,guard=guard):
            start=time.perf_counter()
            device=legacy.configure_device()
            cuda.verified_cuda_uuid(device,gpu)
            with legacy.cuda_adapter(device):
                s1.run(args,ctx,admitted,archived,packages,gpu)
            print("LEASE_SECONDS",seed,target,time.perf_counter()-start,flush=True)


def main():
    parser=ArgumentParser()
    mode=parser.add_subparsers(dest="action",required=True)
    mode.add_parser("gate")
    smoke_args=mode.add_parser("smoke")
    smoke_args.add_argument("seeds",type=int,choices=SEEDS,nargs="+")
    fit=mode.add_parser("fit")
    fit.add_argument("slot",choices=(0,1),type=int)
    fit.add_argument("seed",choices=SEEDS,type=int)
    fit.add_argument("target",choices=BUDGETS[START+1:],type=int)
    args=parser.parse_args()
    with threadpool_limits(2):
        packages=environment()
        if args.action=="gate":
            seal_gate(packages)
        elif args.action=="smoke":
            smoke(packages,args.seeds)
        else:
            train(packages,args.slot,args.seed,args.target)


if __name__=="__main__":
    main()
