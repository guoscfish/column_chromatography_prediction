"""Follow two separate I and C trajectories after their verified L365 outcomes."""
from argparse import ArgumentParser
from pathlib import Path
import os
import sys
import fcntl
from time import perf_counter
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
K=HERE.parent/"kernel"
sys.path.insert(0,str(K))
from replay import (r,G,hist,orig,check,sha,once,read,stable,short,GPU,BRIDGE,FORMAL,SEEDS,
                    public_features,design)
import worker as kernel
from verify import inspect_receipts, role_inputs
OUT=HERE/"training"
ARMS=["I","C"]
BUDGETS=[365,397]
cuda=hist.cuda


def bootstrap():
    """All prior three-arm experiments must be individually checked and complete."""
    for line in (HERE/"logs/freeze.log").read_text().splitlines():
        if "  " in line:
            digest,name=line.split("  ",1)
            check(digest==sha(HERE/name),"pre-fit freeze changed")
    kernel.registry()
    check(read(K/"admission.json")==kernel.acceptance(),"kernel CPU admission mismatch")
    parent=read(kernel.OUT/"complete.json")
    checked=read(K/"verified.json")
    check(parent["run"]==sha(kernel.OUT/"contract.json")==checked["run"]
          and len(parent["groups"])==15 and len(checked["verified"])==90
          and checked["source"]==sha(K/"verify.py"),"kernel not completed and verified")
    return dict(program={f.name:sha(f) for f in [Path(__file__),HERE/"CONTRACT.md",K/"design.py",
             K/"replay.py",K/"verify.py",K/"worker.py",HERE/"inventory.py"]},
             source=sha(kernel.OUT/"complete.json"),source_audit=sha(K/"verified.json"),
             prior=sha(HERE/"prior.json"),bridge=sha(BRIDGE),gpu=GPU,api_calls=0,
             test_truth_access_count=0,gradient_banks=0,seeds=SEEDS,budgets=BUDGETS,arms=ARMS,maximum_new_fits=20)


def root(seed,budget,arm):
    return OUT/f"L{budget}"/f"seed_{seed}"/arm


def decision(seed,budget,arm):
    return HERE/"decisions"/f"L{budget}"/f"seed_{seed}"/f"{arm}.json"


def outcome(seed,budget,arm,prior,prefit,labeled,pool,source,ids,val):
    """Bind a realized child to the exact prior node, selection and model."""
    first=budget==333
    case=kernel.path(seed,budget,arm) if first else root(seed,budget,arm)
    digest=(kernel.directory(seed,budget)/f"{arm}.json") if first else decision(seed,budget,arm)
    d=read(digest)
    i=(budget-333)//32
    origin=case/"trajectory"/f"round_{i:02d}"
    dest=origin.parent/f"round_{i+1:02d}"
    anchor=read(origin.parent/"source.json")
    before,sel,post,rest=r.source_node(origin,seed,i,"purellm_replay",ids,val,labeled,pool)
    check(before["fit"]==prefit["fit"] and anchor["source_receipt_sha256"]==sha(prior/"fit_receipt.json")
          and all(anchor[k]==source[k] for k in ("training","target_scales","context_hash"))
          and sel["outgoing_ids"]==d["ids"]==ids[post[-32:]].tolist()
          and d["summary"]["arm"]==arm and d["summary"]["seed"]==seed and d["summary"]["budget"]==budget,
          "broken source, checkpoint, order, or method")
    fit=r.source_node(dest,seed,i+1,"purellm_replay",ids,val,post,rest,transition=False)
    hist.v3.verify_files(dest,fit["files"])
    result=inspect_receipts(seed,budget,arm,case,origin,before,sel,fit,dest,sha(digest),
                            (kernel.OUT if first else OUT)/"contract.json")
    check(fit["labeled_ids_hash"]==d["summary"]["ordered_next_L"]
          and fit["pool_ids_hash"]==d["summary"]["ordered_next_U"]
          and read(dest/"model/training_progress.json")["training_seed"]==source["training"]["seed"]
          and fit["fit"]["initialization_hash"]==prefit["fit"]["initialization_hash"]
          and fit["fit"]["member"]==fit["fit"]["test_labels_used_for_fit_or_checkpoint_selection"]==0
          and fit["fit"]["train_rows"]==budget+32 and fit["fit"]["validation_rows"]==416,
          "child receipt or paired RNG differs")
    if first:
        check(read(kernel.OUT/"complete.json")["groups"][f"{seed}_333"][arm]==sha(case/"result.json"),
              "first-step kernel receipt drift")
    return dest,fit,post,rest


def choose(frame,seed,budget,arm,prior,prefit,labeled,pool):
    check(budget==len(labeled) and budget in BUDGETS and arm in ARMS,"foreign stage")
    data=frame.iloc[np.r_[labeled,pool]]
    ids=data.sample_id.tolist()
    mol=data.canonical_smiles.to_numpy()
    x=data.x.to_numpy()
    check(prefit["labeled_ids_hash"]==stable(ids[:budget]) and prefit["pool_ids_hash"]==stable(ids[budget:]),
          "foreign ordered support")
    intercept=design.select(ids,mol,x,budget,seed,"I")
    result=intercept
    slots=mol[budget:][intercept["batch"]]
    if arm=="C":
        result=design.select(ids,mol,x,budget,seed,"C",slots=slots)
        check(list(slots)==list(mol[budget:][result["batch"]]),"slot pattern mismatch")
    batch=[ids[budget+i] for i in result["batch"]]
    old=set(mol[:budget])
    expected=stable(ids[:budget]+batch)
    check(not any(rec["L"]==expected for rec in read(HERE/"prior.json")),"existing ordered fit needs review")
    summary=dict(seed=seed,budget=budget,arm=arm,ordered_next_L=expected,
        ordered_next_U=stable([name for name in ids[budget:] if name not in set(batch)]),
        batch=stable(batch),L=prefit["labeled_ids_hash"],U=prefit["pool_ids_hash"],
        origin=sha(prior/"fit_receipt.json"),checkpoint=prefit["fit"]["checkpoint_sha256"],
        unique_molecules=len(set(slots)),new_to_L=len(set(slots)-old),
        ell=result["ell"],gain=result["initial"]-result["final"],ties=sum(t["ties"]>1 for t in result["trace"]))
    return dict(summary=summary,ids=batch,intercept=intercept,decision=result,
                public_features=stable([ids,mol.tolist(),x.tolist()]),contract=sha(HERE/"CONTRACT.md"))


def initial(seed):
    split,ids,smiles,l0,val=role_inputs(seed)
    p=r.paths(G,seed,333)
    state,start,_,_=r.qualify(p)
    source=read(p.scientific.parent/"source.json")
    return (p.scientific,start,state.labeled,state.pool),(source,ids,val)


def fit_one(ctx,budget,arm,previous,d):
    seed=ctx.seed
    case=root(seed,budget,arm)
    prior,prefit,labeled,pool=previous
    file=decision(seed,budget,arm)
    check(d==read(file) and ctx.ids(pool[d["decision"]["batch"]])==d["ids"]
          and d["summary"]["origin"]==sha(prior/"fit_receipt.json"),"missing sealed decision")
    admitted=dict(labeled=labeled,pool=pool,checkpoint=prior/"model/best.pt",fit=prefit["fit"],
                  origin=f"kernel_{arm}_L{budget}",source_receipt_sha256=d["summary"]["origin"])
    state=hist.v4.PairedTrajectory("purellm_replay",ctx,case/"trajectory",FORMAL/"trajectories",
               admitted,(budget-333)//32,dict(outgoing_ids=d["ids"],source_sha256=sha(file)))
    begin=state.directory
    baseline=state.fit_current()
    check(baseline["reused_stage_a"] and baseline["fit"]==prefit["fit"]
          and all(np.isclose(baseline["validation"][k],v,atol=2e-7,rtol=0) for k,v in prefit["validation"].items()),
          "prior checkpoint drift")
    chosen=state.select(baseline)
    check(chosen["outgoing_ids"]==d["ids"] and not chosen["auxiliary_fits"]
          and chosen["acquisition_contract"]["audit"]["archived_B32_source_sha256"]==sha(file),"selection drift")
    state.reveal_next(chosen)
    dest=state.directory
    check(stable(ctx.ids(state.labeled))==d["summary"]["ordered_next_L"]
          and stable(ctx.ids(state.pool))==d["summary"]["ordered_next_U"],"wrong realized transition")
    intent=case/"intent.json"
    requested=dict(seed=seed,budget=budget,arm=arm,run=sha(OUT/"contract.json"),decision=sha(file),
                   gpu=GPU,selection=sha(begin/"selection_receipt.json"),reveal=sha(begin/"reveal_receipt.json"),
                   anchor=sha(begin/"fit_receipt.json"))
    status=cuda.fit_recovery_status(dest/"model")
    if intent.exists():
        check(read(intent)==requested and status=="complete","unresolved intent; review interrupted fit")
    else:
        check(status=="unstarted" and not (case/"result.json").exists()
              and len(list(OUT.glob("L*/seed_*/*/intent.json")))<20,"unbound model or quota reached")
        once(intent,requested)
    after=state.fit_current()
    state.verify_fit(after)
    orig.admission._verify_fit(dest,ctx,stable(ctx.context_contract),state.labeled,state.truth,after)
    result=dict(**requested,intent=sha(intent),fit_receipt=sha(dest/"fit_receipt.json"),
        checkpoint=after["fit"]["checkpoint_sha256"],metrics=after["validation"],
        initialization=after["fit"]["initialization_hash"],training_seed=ctx.training_config(0)["seed"],
        training_seconds=after["fit"]["training_seconds"],fit_wall_seconds=after["fit_wall_seconds"],
        train_validation_checkpoint_seconds=after["training_timing"]["training_validation_checkpoint_seconds"],
        diagnostic_seconds=after["diagnostic_wall_seconds"],
        anchor_seconds=baseline["fit_wall_seconds"]+baseline["diagnostic_wall_seconds"],
        selection_seconds=chosen["elapsed_seconds"],gradient_banks=0,api_calls=0,test_truth_access_count=0)
    once(case/"result.json",result)
    print("SEALED",seed,budget,arm,status,round(result["metrics"]["combined_normalized_rmse"],7),
          round(result["training_seconds"],2),flush=True)


def bind(seed):
    return {f"{arm}_{b}":sha(root(seed,b,arm)/"result.json") for arm in ARMS for b in BUDGETS}


def step(seed,frame,smoke=False):
    start,role=initial(seed)
    source,ids,val=role
    check(frame.sample_id.tolist()==ids.tolist(),"row order differs")
    ctx=hist.seq.SequentialSeedContext(seed,orig.admission.formal_partition(seed),
                                        HERE/"contexts"/str(seed),orig.PREREG)
    check(source["training"]==ctx.training_config(0) and source["context_hash"]==stable(ctx.context_contract)
          and source["target_scales"]==ctx.preprocessing["target_scales"],"context mismatch")
    for arm in ARMS:
        prev=outcome(seed,333,arm,*start,*role)
        for b in BUDGETS:
            if (HERE/"PAUSE").exists():
                print("PAUSED",seed,b,arm)
                sys.exit(75)
            decision_data=choose(frame,seed,b,arm,*prev)
            dest=decision(seed,b,arm)
            once(dest,decision_data)
            duplicated=[f for f in (HERE/"decisions"/f"L{b}").glob("seed_*/*.json")
                        if read(f)["summary"]["ordered_next_L"]==decision_data["summary"]["ordered_next_L"]]
            check(duplicated==[dest],"review ordered duplicate")
            if smoke:
                print("CPU PASS",seed,arm,b,sha(dest),flush=True)
                break
            fit_one(ctx,b,arm,prev,decision_data)
            prev=outcome(seed,b,arm,*prev,*role)


def main(mode):
    if mode!="smoke":
        check(cuda.bind_cuda_before_runtime(0)==GPU and os.environ["CUDA_VISIBLE_DEVICES"]==GPU,"wrong GPU")
    contract=bootstrap()
    frame=public_features()
    if mode=="smoke":
        for seed in SEEDS:
            step(seed,frame,True)
        once(HERE/"admission.json",contract)
        return
    check(read(HERE/"admission.json")==contract,"missing CPU admission")
    lockdir=FORMAL/"physical_gpu_leases"/GPU
    lock,=lockdir.glob("physical-gpu-*.lock")
    check(lock.name=="physical-gpu-0.lock" and lock.is_file(),"wrong lock")
    OUT.mkdir(exist_ok=True)
    if mode=="continue":
        check(read(OUT/"pilot.json")==bind(157),"missing 157 acceptance")
    with (HERE/".worker.lock").open("a") as lane:
        fcntl.flock(lane,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with short.physical_lease(lock,GPU):
            started=perf_counter()
            legacy=cuda.legacy_adapter()
            device=legacy.configure_device()
            cuda.verified_cuda_uuid(device,GPU)
            once(OUT/"contract.json",dict(**contract,admission=sha(HERE/"admission.json")))
            with legacy.cuda_adapter(device),patch.object(cuda,"current_gradient_bank",side_effect=AssertionError):
                for seed in ([157] if mode=="pilot" else SEEDS[1:]):
                    step(seed,frame)
                    if seed==157:
                        once(OUT/"pilot.json",bind(seed))
                    print("PASS GROUP",seed,flush=True)
            if mode=="continue":
                once(OUT/"complete.json",dict(run=sha(OUT/"contract.json"),
                     groups={str(seed):bind(seed) for seed in SEEDS}))
            print("LEASE_SECONDS",perf_counter()-started,flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("mode",choices=["smoke","pilot","continue"])
    with threadpool_limits(2):
        main(parser.parse_args().mode)
