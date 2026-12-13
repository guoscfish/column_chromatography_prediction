"""EIAS-only sealed-source qualification. Never read proposal text or request files."""
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import repeat as old
from rules import (ARMS,BRIDGE,GPU,OLD,PAIR,ROOT,SEEDS,check,controls,fixed_inputs,
                   member0_check,read,score_check,sha,validate_row)

ARCHIVE = OLD/"output"
EVIDENCE = ROOT/"evidence"
WORK = ROOT/"private"
FORMAL = Path(os.environ["FORMAL"])
PARITY = [Path(os.environ["R"])/"parity"/uuid/"hardware_parity.json" for uuid in GPU]


def device_lock(slot):
    folder=FORMAL/"physical_gpu_leases"/GPU[slot]
    lock=folder/f"physical-gpu-{slot}.lock"
    check(lock.is_file() and list(folder.glob("physical-gpu-*.lock"))==[lock], "missing or ambiguous GPU lease")
    return lock


def qualify():
    lock=fixed_inputs(ARCHIVE)
    check(old.HERE==OLD and old.OUTPUT==ARCHIVE,"wrong repeat module")
    old.orig.check_inputs()
    old.hist.v3.verify_frozen_config(read(Path(os.environ["STAGE"])/"queue_contract.json"))
    legacy=old.cuda.legacy_adapter()
    _,packages=legacy.frozen_inputs()
    check(packages==read(ARCHIVE/"run.json")["packages"],"changed training environment")
    for slot in (0,1):
        check(sha(PARITY[slot])==BRIDGE[slot],"parity bridge changed")
        old.short.admitted_device(old.SOURCE,packages,GPU[slot],PARITY[slot])
        device_lock(slot)
    return lock,legacy,packages


def context(seed,ctrl):
    ctx=old.seq.SequentialSeedContext(seed,old.orig.admission.formal_partition(seed),
                                      WORK/"contexts"/str(seed),old.orig.PREREG)
    check(old.stable(ctx.context_contract)==ctrl["context"] and len(ctx.roles["validation"])==416
          and ctx.preprocessing["target_scales"]==ctrl["scale"],"changed split or normalization")
    return ctx


def smoke(seed):
    refs=controls(ARCHIVE,seed)
    ctx=context(seed,refs["S",0])
    for arm in ("S","N"):
        # Only pre-existing, verified positive controls are opened here. No new A/B proposal.
        _,_,fit,base=old.load(ctx,365,arm)
        check(old.record(ctx,base,0,fit["fit"],fit["validation"],None,"member0")==refs[arm,0],
              "old accepted control did not replay")
        for m in (1,2):
            check(old.seq.initialization_seed(seed,m)==refs[arm,m]["initialization"]
                  and ctx.training_config(m)["seed"]==refs[arm,m]["training_seed"],"old member RNG drift")
    print("PASS CPU control 365",seed,"S/N accepted order and members 0/1/2",flush=True)


def validate_source(ctx,seed,arm,record,score_sha,refs,packages):
    """Require immutable fit and accepted B32 before revealing any acquired values."""
    root=PAIR/arm
    node=root/f"rounds/S-{seed}"
    a,b=node/"round_00",node/"round_01"
    local=root/f"receipts/seed_{seed}_L365.json"
    check(sha(local)==record["receipt_sha256"] and all(record[k]==v for k,v in read(local).items()),
          "member0 downstream summary differs from its real trajectory")
    contract=read(node/"contract.json")
    check(sha(node/"contract.json")==record["contract_sha256"] and contract["score_sha256"]==score_sha
          and contract["route"]=="scientific-sol-pair-20261213-"+arm
          and contract["model"]=="gpt-6.2-sol" and contract["effort"]=="max" and contract["seed"]==seed
          and contract["budgets"]==[333,365] and contract["packages"]==packages
          and contract["source_fit_sha256"]==sha(old.replay.paths(old.G,seed,333).scientific/"fit_receipt.json")
          and contract["bridge_sha256"]==BRIDGE[1] and contract["physical_gpu_uuid"]==GPU[1]
          and contract["maximum_main_fits"]==1 and contract["test_truth_access_count"]==0
          and all(contract["code"][name]==sha(PAIR/"worker"/name)
                  for name in ("train.py","sol_state.py","stage_first.py")), "wrong primary training contract")
    intent=read(node/"intent_r0.json")
    check(sha(node/"intent_r0.json")==record["intent_sha256"]
          and intent["ordered_batch_sha256"]==record["ordered_batch_sha256"]
          and intent["accepted_sha256"]==record["accepted_sha256"]==sha(a/"proposal_receipt.json")
          and intent["source_fit_receipt_sha256"]==sha(a/"fit_receipt.json")
          and intent["contract_sha256"]==record["contract_sha256"] and intent["round"]==0
          and sha(a/"selection_receipt.json")==record["selection_sha256"]
          and sha(a/"reveal_receipt.json")==record["reveal_sha256"]
          and sha(b/"fit_receipt.json")==record["fit_receipt_sha256"],"missing acceptance, intent or reveal")
    prior,fit=read(a/"fit_receipt.json"),read(b/"fit_receipt.json")
    check(prior["fit"]["checkpoint_sha256"]==record["source_checkpoint_sha256"]==sha(a/"model/best.pt")
          and prior["labeled_ids_hash"]==refs["S",0]["previous_L"]
          and prior["pool_ids_hash"]==refs["S",0]["previous_U"]
          and fit["fit"]["checkpoint_sha256"]==record["checkpoint_sha256"]==sha(b/"model/best.pt")
          and fit["validation"]==record["development"] and fit["labeled_ids_hash"]==record["labeled_ids_hash"]
          and fit["pool_ids_hash"]==record["pool_ids_hash"] and not fit["reused_stage_a"],
          "member 0 model, score or support changed")
    old.hist.v3.verify_files(b,fit["files"])
    # Redirect only the in-memory source lookup. Never call old.context or old.main.
    case=dict(fit_sha=record["fit_receipt_sha256"],nrmse=record["development"][old.ERR],
              origin=record["source_checkpoint_sha256"])
    with patch.dict(old.CASES,{(seed,365,arm):case}),patch.dict(old.METHOD,{arm:old.hist.METHOD}), \
         patch.object(old,"source",return_value=b):
        obj=old.load(ctx,365,arm)
    train,_,verified,base=obj
    check(len(train)==365 and verified==fit and base["batch"]==record["ordered_batch_sha256"]
          and base["L"]==record["labeled_ids_hash"] and base["U"]==record["pool_ids_hash"],
          "different frozen L365 order")
    row=old.record(ctx,base,0,fit["fit"],fit["validation"],GPU[1],"member0")
    validate_row(row,seed,arm,0,refs["S",0])
    return obj,row


def qualify_seed(seed,lock,packages,seal):
    """A score is required before even checking a public outcome marker for an arm."""
    refs=controls(ARCHIVE,seed)
    score_path=PAIR/f"scores/{seed}.json"
    if not score_path.is_file():
        check(not (EVIDENCE/f"seed_{seed}/score.json").exists(), "previous score disappeared")
        print(seed,"PENDING_SCORE",flush=True)
        return None
    score=read(score_path)
    accepted=score_check(seed,score,lock,refs["S",0])
    digest=sha(score_path)
    folder=EVIDENCE/f"seed_{seed}"
    seal(folder/"score.json",score)
    check(digest==sha(folder/"score.json"),"copy of score differs")
    objects,records,aliases={},{},{}
    ctx=None
    for arm in ARMS:
        dest=folder/arm/"member0.json"
        if arm not in accepted:
            check(not dest.exists(),"prior acceptance changed")
            print(seed,arm,"SCIENTIFIC_REJECTED",flush=True)
            continue
        summary_path=PAIR/f"summaries/{seed}-{arm}.json"
        if not summary_path.is_file():
            check(not dest.exists(),"primary receipt disappeared")
            print(seed,arm,"PENDING_MEMBER_0",flush=True)
            continue
        record=read(summary_path)
        canonical=member0_check(seed,arm,record,score,digest)
        if canonical!=arm:
            check(canonical in records and all(records[canonical][k]==record[k] for k in
                  ("receipt_sha256","fit_receipt_sha256","checkpoint_sha256","ordered_batch_sha256",
                   "development","selection_sha256","reveal_sha256","labeled_ids_hash","pool_ids_hash")),
                  "unbound duplicate outcome")
            aliases[arm]=canonical
            row=dict(read(folder/canonical/"member0.json")["row"],arm=arm)
        else:
            if ctx is None:
                ctx=context(seed,refs["S",0])
            objects[arm],row=validate_source(ctx,seed,arm,record,digest,refs,packages)
        records[arm]=record
        seal(dest,dict(summary_sha256=sha(summary_path),score_sha256=digest,canonical=canonical,row=row))
        print(seed,arm,"VERIFIED_MEMBER_0","alias" if arm in aliases else "distinct",flush=True)
    return ctx,objects,refs,accepted,aliases
