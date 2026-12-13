"""Check all continuous curves before development-only aggregate scoring."""
from pathlib import Path
import sys
import os
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from run import (HERE,K,OUT,r,G,hist,orig,sha,once,read,stable,check,bootstrap,
                 initial,outcome,choose,bind,decision,root,public_features,SEEDS,BUDGETS,ARMS)
from verify import development,role_inputs,row_metrics


def historical(seed,start,role):
    records=read(HERE/"historical.json")["records"]
    records={(x["strategy"],x["budget"]):x for x in records if x["seed"]==seed}
    check(len(records)==8,"historical reference missing")
    source,ids,val=role
    states={}
    for arm,method in [("S",hist.METHOD),("N","current_ivr")]:
        _,original,labeled,pool=start
        for i in range(4):
            b=333+i*32
            rec=records[arm,b]
            node=G/rec["source"]
            data=r.source_node(node,seed,i,method,ids,val,labeled,pool,transition=i<3)
            fit=data[0] if i<3 else data
            check(sha(node/"fit_receipt.json")==rec["fit_receipt_sha256"]
                  and fit["fit"]["checkpoint_sha256"]==rec["checkpoint_sha256"]
                  and rec["labeled_ids_hash"]==fit["labeled_ids_hash"]
                  and rec["pool_ids_hash"]==fit["pool_ids_hash"]
                  and fit["fit"]["initialization_hash"]==original["fit"]["initialization_hash"],
                  "historical binding changed")
            if not i:
                check(original["fit"]==fit["fit"],"different L333 anchor")
            states[arm,b]=(node,fit,labeled,pool)
            if i<3:
                labeled,pool=data[2:]
    return states


def main(history_only=False):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","use CPU for verification")
    if not history_only:
        check(read(HERE/"admission.json")==bootstrap() and
              read(OUT/"contract.json")==dict(**bootstrap(),admission=sha(HERE/"admission.json"))
              and read(OUT/"pilot.json")==bind(157) and len(list(OUT.glob("L*/seed_*/*/intent.json")))==20
              and read(OUT/"complete.json")==dict(run=sha(OUT/"contract.json"),groups={str(s):bind(s) for s in SEEDS}),
              "incomplete or inconsistent run")
    frame=public_features()
    data=[]
    for seed in SEEDS:
        start,role=initial(seed)
        states=historical(seed,start,role)
        if history_only:
            print("PASS HISTORICAL",seed,len(states),flush=True)
            continue
        for arm in ARMS:
            prev=start
            states[arm,333]=start
            for budget in (333,365,397):
                if budget!=333:
                    d=choose(frame,seed,budget,arm,*prev)
                    check(d==read(decision(seed,budget,arm)),"different decision on replay")
                prev=outcome(seed,budget,arm,*prev,*role)
                states[arm,budget+32]=prev
        split,ids,smiles,l0,val=role_inputs(seed)
        truth=development(split,ids,val)
        for (arm,budget),(node,fit,labeled,pool) in states.items():
            record=row_metrics(seed,budget,arm,truth,role[0]["target_scales"],smiles,l0,val,node,fit,labeled)
            if arm in ARMS and budget>365:
                rec=root(seed,budget-32,arm)/"result.json"
                d=read(decision(seed,budget-32,arm))
                check(record["new_to_L"]==d["summary"]["new_to_L"],"support mismatched")
                record.update(result=sha(rec),intent=read(rec)["intent"],
                              decision=sha(decision(seed,budget-32,arm)),
                              prior=sha(G/dict_path(states,arm,budget-32)/"fit_receipt.json"),
                              training_seconds=read(rec)["training_seconds"],
                              epochs=fit["fit"]["epochs_run"],best_epoch=fit["fit"]["best_epoch"])
            data.append(record)
        print("RECOMPUTED",seed,len(states),flush=True)
    if not history_only:
        once(HERE/"verified.json",dict(run=sha(OUT/"contract.json"),historical=sha(HERE/"historical.json"),
             source=sha(Path(__file__)),verified=data))


def dict_path(states,arm,budget):
    return states[arm,budget][0].relative_to(G)


if __name__=="__main__":
    with threadpool_limits(2):
        tic=perf_counter()
        main(sys.argv[1:]==["--history-only"])
        print("VERIFIED IN",round(perf_counter()-tic,3))
