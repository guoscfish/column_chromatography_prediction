"""CPU admission and a sequential GPU lane for 45 sealed one-step interventions."""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
import os
import sys
from time import perf_counter
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_limits
from replay import (r, G, hist, orig, check, sha, once, read, stable, short, GPU, BRIDGE,
                    FORMAL, HERE, SEEDS, BUDGETS, ARMS, environment, public_features,
                    program, directory, decide)

cuda = hist.cuda
OUT = HERE/"training"
FROZEN = HERE/"frozen.json"
ANCHORS = HERE/"admission.json"


def registry():
    d=read(FROZEN)
    check(d["program"] == program() and d["packages"] == environment() and d["parity"] == sha(BRIDGE)
          and d["gpu"] == GPU and not d["prior"]["matches"] and not d["prior"]["errors"],
          "training environment or decision code drift")
    rows={(row["seed"],row["budget"],row["arm"]):row for row in d["rows"]}
    check(set(rows)=={(s,b,a) for s in SEEDS for b in BUDGETS for a in ARMS}
          and len(d["rows"])==len({row["ordered_next_L"] for row in d["rows"]})==45,
          "missing or repeated decision")
    for (seed,budget,arm),rec in rows.items():
        path=directory(seed,budget)/f"{arm}.json"
        q=read(path)
        check(sha(path)==rec["decision_sha"] and dict(q["summary"],decision_sha=sha(path))==rec
              and len(set(q["ids"]))==len(q["ids"])==32 and stable(q["ids"])==rec["batch"]
              and q["source"]["contract"]==d["program"], "invalid sealed batch")
    return rows


def context(seed):
    return hist.seq.SequentialSeedContext(seed,orig.admission.formal_partition(seed),
                                         HERE/"contexts"/str(seed),orig.PREREG)


def path(seed,budget,arm):
    return OUT/f"L{budget}"/f"seed_{seed}"/arm


def check_source(ctx,budget,records):
    seed=ctx.seed
    p=r.paths(G,seed,budget)
    origin=p.scientific
    anchor=read(origin.parent/"source.json")
    fit=read(origin/"fit_receipt.json")
    labeled,pool=(orig.phase_integrity.checked_array(origin,fit,name)
                  for name in ("labeled_indices","unlabeled_indices"))
    check(anchor["training"]==ctx.training_config(0) and anchor["context_hash"]==stable(ctx.context_contract)
          and anchor["target_scales"]==ctx.preprocessing["target_scales"]
          and len(labeled)==budget and len(pool)==3330-budget
          and np.array_equal(labeled[:333],ctx.roles["l0"])
          and np.array_equal(np.sort(np.r_[labeled[333:],pool]),np.sort(ctx.roles["u0"])),
          "training contract, split or scaler drift")
    admitted=dict(labeled=labeled,pool=pool,checkpoint=origin/"model/best.pt",fit=fit["fit"],
                  origin=f"scientific_L{budget}",source_receipt_sha256=sha(origin/"fit_receipt.json"))
    orig.admission._bound_state(admitted["origin"],admitted["checkpoint"],fit["fit"]["checkpoint_state_hash"])
    for arm in ARMS:
        q=read(directory(seed,budget)/f"{arm}.json")
        source=q["source"]
        rec=records[seed,budget,arm]
        check(sha(origin.parent/"source.json")==source["source_sha"]
              and source["fit_sha"]==admitted["source_receipt_sha256"]
              and source["numeric_sha"]==sha(p.numeric/"fit_receipt.json")
              and sha(admitted["checkpoint"])==rec["source_checkpoint"]==fit["fit"]["checkpoint_sha256"]
              and stable(ctx.ids(labeled))==rec["L"] and stable(ctx.ids(pool))==rec["U"]
              and ctx.ids(pool[q["decision"]["batch"]])==q["ids"], "decision or anchor moved")
    return p,fit,admitted


def acceptance():
    return dict(frozen=sha(FROZEN),worker=sha(Path(__file__)),pilot_seed=157,
                codes={f.name:sha(f) for f in (Path(hist.v4.__file__),Path(hist.v3.__file__),
                     Path(hist.seq.__file__),Path(short.__file__),Path(r.__file__))},seeds=SEEDS,
                arms=ARMS,budgets=BUDGETS,new_limit=45,gradient_banks=0,api_calls=0,
                gpu=GPU,bridge=sha(BRIDGE),test_truth_access_count=0)


def smoke(records):
    frame=public_features()
    for seed in SEEDS:
        ctx=context(seed)
        for budget in BUDGETS:
            check(decide(frame,seed,budget)==[records[seed,budget,a] for a in ARMS],"decision replay differs")
            check_source(ctx,budget,records)
            print("VERIFIED",seed,budget,flush=True)
    once(ANCHORS,acceptance())
    print("ADMITTED",sha(ANCHORS),flush=True)


def run_fit(ctx, p, original, admitted, proposal):
    budget,seed,arm=p.budget,p.seed,proposal["arm"]
    case=path(seed,budget,arm)
    decision=read(directory(seed,budget)/f"{arm}.json")
    options=dict(outgoing_ids=decision["ids"],source_sha256=proposal["decision_sha"])
    trajectory=hist.v4.PairedTrajectory("purellm_replay",ctx,case/"trajectory",FORMAL/"trajectories",
                                         admitted,p.index,options)
    prior=trajectory.directory
    anchor=trajectory.fit_current()
    check(anchor["fit"]==original["fit"] and anchor["reused_stage_a"] and
          all(np.isclose(anchor["validation"][key],val,rtol=0,atol=2e-7) for key,val in original["validation"].items()),
          "different starting model")
    selection=trajectory.select(anchor)
    check(selection["outgoing_ids"]==decision["ids"] and selection["auxiliary_fits"]==[]
          and selection["acquisition_contract"]["audit"]["archived_B32_source_sha256"]==proposal["decision_sha"],
          "selection was not the archived proposal")
    trajectory.reveal_next(selection)
    dest=trajectory.directory
    status=cuda.fit_recovery_status(dest/"model")
    check(stable(ctx.ids(trajectory.labeled))==proposal["ordered_next_L"]
          and stable(ctx.ids(trajectory.pool))==proposal["ordered_next_U"], "training support mismatch")
    requested=dict(seed=seed,budget=budget,arm=arm,run=sha(OUT/"contract.json"),
                   decision=proposal["decision_sha"],gpu=GPU,selection=sha(prior/"selection_receipt.json"),
                   reveal=sha(prior/"reveal_receipt.json"),anchor=sha(prior/"fit_receipt.json"))
    intent=case/"intent.json"
    if intent.is_file():
        check(requested==read(intent) and status=="complete","partial fit or unresolved intent; manual review")
    else:
        check(status=="unstarted" and not (case/"result.json").exists()
              and len(list(OUT.glob("L*/seed_*/*/intent.json")))<45,"invalid fit status or quota")
        once(intent,requested)
    after=trajectory.fit_current()
    trajectory.verify_fit(after)
    check(not after["reused_stage_a"] and after["active_labels"]==budget+32
          and after["test_truth_access_count"]==after["fit"]["member"]==0
          and after["fit"]["validation_rows"]==416 and after["fit"]["train_rows"]==budget+32
          and after["fit"]["test_labels_used_for_fit_or_checkpoint_selection"]==0
          and read(dest/"model/training_progress.json")["training_seed"]==ctx.training_config(0)["seed"]
          and cuda.fit_recovery_status(dest/"model")=="complete","fit incomplete or contract changed")
    orig.admission._verify_fit(dest,ctx,stable(ctx.context_contract),trajectory.labeled,trajectory.truth,after)
    receipt=dict(**requested,intent=sha(intent),fit_receipt=sha(dest/"fit_receipt.json"),
                 checkpoint=after["fit"]["checkpoint_sha256"],metrics=after["validation"],
                 initialization=after["fit"]["initialization_hash"],training_seed=ctx.training_config(0)["seed"],
                 training_seconds=after["fit"]["training_seconds"],fit_wall_seconds=after["fit_wall_seconds"],
                 train_validation_checkpoint_seconds=after["training_timing"]["training_validation_checkpoint_seconds"],
                 diagnostic_seconds=after["diagnostic_wall_seconds"],
                 anchor_seconds=anchor["fit_wall_seconds"]+anchor["diagnostic_wall_seconds"],
                 selection_seconds=selection["elapsed_seconds"],gradient_banks=0,api_calls=0,test_truth_access_count=0)
    once(case/"result.json",receipt)
    print("SEALED",seed,budget,arm,status,round(after["validation"]["combined_normalized_rmse"],7),
          round(receipt["training_seconds"],2),flush=True)


def group(seed,budget):
    return {arm:sha(path(seed,budget,arm)/"result.json") for arm in ARMS}


def pilot(budget):
    return OUT/f"L{budget}"/"pilot.json"


def run(mode,records):
    check(read(ANCHORS)==acceptance(),"CPU checks missing or changed")
    lockdir=FORMAL/"physical_gpu_leases"/GPU
    lock,=lockdir.glob("physical-gpu-*.lock")
    check(lock.name=="physical-gpu-0.lock" and lock.is_file(),"unqualified GPU lock")
    if mode=="continue":
        check(read(pilot(333))==group(157,333),"157 pilot required")
    OUT.mkdir(exist_ok=True)
    with (HERE/".worker.lock").open("a") as local:
        fcntl.flock(local,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with short.physical_lease(lock,GPU):
            start=perf_counter()
            legacy=cuda.legacy_adapter()
            device=legacy.configure_device()
            cuda.verified_cuda_uuid(device,GPU)
            once(OUT/"contract.json",dict(**acceptance(),admission=sha(ANCHORS)))
            with legacy.cuda_adapter(device),patch.object(cuda,"current_gradient_bank",side_effect=AssertionError):
                for budget in BUDGETS:
                    for seed in SEEDS:
                        if seed!=157:
                            check(read(pilot(budget))==group(157,budget),"stage pilot changed")
                        if mode=="continue" and seed==157 and budget==333:
                            continue
                        ctx=context(seed)
                        p,original,admitted=check_source(ctx,budget,records)
                        for arm in ARMS:
                            if (HERE/"PAUSE").exists():
                                print("PAUSED",seed,budget,arm)
                                sys.exit(75)
                            run_fit(ctx,p,original,admitted,records[seed,budget,arm])
                        if seed==157:
                            once(pilot(budget),group(seed,budget))
                        print("GROUP PASS",seed,budget,flush=True)
                        if mode=="pilot":
                            print("LEASE_SECONDS",perf_counter()-start,flush=True)
                            return
            once(OUT/"complete.json",dict(run=sha(OUT/"contract.json"),
                 groups={f"{s}_{b}":group(s,b) for s in SEEDS for b in BUDGETS}))
            print("LEASE_SECONDS",perf_counter()-start,flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("mode",choices=["audit","pilot","continue"])
    mode=parser.parse_args().mode
    if mode!="audit":
        check(cuda.bind_cuda_before_runtime(0)==GPU and os.environ["CUDA_VISIBLE_DEVICES"]==GPU,
              "only the admitted EIAS slot 0 is allowed")
    with threadpool_limits(2):
        catalog=registry()
        if mode=="audit":
            smoke(catalog)
        else:
            run(mode,catalog)
