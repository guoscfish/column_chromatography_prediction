"""Read-only CPU verification of sealed decisions, trajectories, costs and fixed L333 strata."""
from pathlib import Path
from time import perf_counter
import os
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore
from src.qgeognn_al.resources import SOURCE_DATA
from src.qgeognn_al.evaluation.point import point_metrics
from worker import (r, G, hist, orig, check, sha, once, read, stable, GPU, HERE,
                    OUT, ANCHORS, SEEDS, BUDGETS, ARMS, registry, public_features,
                    path, directory, decide, acceptance, group, pilot)

ERR="combined_normalized_rmse"


def inspect_receipts(seed,budget,arm,base,origin,prior,selection,next_record,destination,decision_digest,contract):
    intent=read(base/"intent.json")
    result=read(base/"result.json")
    receipt=read(origin.parent/"source.json")
    check(sha(base/"intent.json")==result["intent"]
          and all(result.get(k)==v for k,v in intent.items())
          and intent["seed"]==seed and intent["budget"]==budget and intent["arm"]==arm
          and intent["run"]==sha(contract) and intent["gpu"]==GPU
          and intent["decision"]==decision_digest==receipt["options"]["source_sha256"]
          and selection["acquisition_contract"]["audit"]["archived_B32_source_sha256"]==decision_digest
          and sha(origin/"fit_receipt.json")==intent["anchor"]
          and sha(origin/"selection_receipt.json")==intent["selection"]
          and sha(origin/"reveal_receipt.json")==intent["reveal"]
          and receipt["options"]["outgoing_ids"]==selection["outgoing_ids"]
          and receipt["source_receipt_sha256"]==prior["source_fit_receipt_sha256"]
          and not next_record["reused_stage_a"]
          and result["metrics"]==next_record["validation"]
          and result["fit_receipt"]==sha(destination/"fit_receipt.json")
          and result["checkpoint"]==next_record["fit"]["checkpoint_sha256"]
          and result["training_seconds"]==next_record["fit"]["training_seconds"]
          and result["train_validation_checkpoint_seconds"]==next_record["training_timing"]["training_validation_checkpoint_seconds"]
          and result["initialization"]==next_record["fit"]["initialization_hash"]
          and result["training_seed"]==receipt["training"]["seed"]
          and result["api_calls"]==result["gradient_banks"]==result["test_truth_access_count"]==0,
          f"intent, result or model drift: {base}")
    return result


def role_inputs(seed):
    split=orig.admission.formal_partition(seed)
    ids,smiles=split.sample_id.astype(str).to_numpy(),split.canonical_smiles.to_numpy()
    l0,val=(split.loc[split.role==role,"canonical_index"].to_numpy(int) for role in ("l0","validation"))
    return split,ids,smiles,l0,val


def development(split,ids,val):
    store=RestrictedLabelStore(SOURCE_DATA,split)
    truth=store.reveal(ids[val].tolist(),"initial_fit")
    check(len(store.audit)==1 and store.audit[0]["roles"]=="validation" and len(val)==416,
          "unexpected truth access")
    return truth


def row_metrics(seed,budget,arm,truth,scale,smiles,l0,val,dest,fit,labeled):
    preds=orig.phase_integrity.checked_array(dest,fit,"validation_predictions")
    values=point_metrics(truth,preds,scale)
    check(values["all_outputs_finite"] and all(abs(float(fit["validation"][key])-v)<=2e-7
          for key,v in values.items()),f"development score drift: {dest}")
    seen=np.isin(smiles[val],smiles[l0])
    new=smiles[labeled][-32:] if len(labeled)>333 else []
    observed=np.isin(smiles[val],smiles[labeled])
    error=np.square((truth.astype(float)-preds[:,[1,4]])/[scale["V1"],scale["V2"]]).mean(axis=1)
    summary=dict(seed=seed,budget=budget,arm=arm,active_labels=len(labeled),
        fit_receipt_sha=sha(dest/"fit_receipt.json"),checkpoint=fit["fit"]["checkpoint_sha256"],
        prediction=fit["files"]["validation_predictions.npy"],L=fit["labeled_ids_hash"],U=fit["pool_ids_hash"],
        source=str(dest.relative_to(G)),initialization=fit["fit"]["initialization_hash"],
        selected_molecules=len(set(new)),new_to_L=len(set(new)-set(smiles[labeled[:-32]])),
        new_to_L333=len(set(new)-set(smiles[l0])),n_labeled_molecules=len(set(smiles[labeled])),
        **values)
    for label,mask in (("seen",seen),("unseen",~seen)):
        count=np.count_nonzero(mask)
        keys,groups=np.unique(smiles[val][mask],return_inverse=True)
        by_mol=np.bincount(groups,weights=error[mask])/np.bincount(groups)
        values=point_metrics(truth[mask],preds[mask],scale)
        check(np.isclose(values[ERR], np.sqrt(error[mask].mean()),rtol=0,atol=3e-7),"stratum drift")
        summary.update({f"{label}_{k}":v for k,v in dict(rows=int(count),distinct=len(keys),
            sse=float(error[mask].sum()),nrmse=values[ERR],macro_nrmse=float(np.sqrt(by_mol.mean())),
            V1_rmse=values["V1_rmse"],V2_rmse=values["V2_rmse"],
            covered_rows=int(np.sum(mask&observed))).items()})
    return summary


def verify_case(seed,budget):
    p=r.paths(G,seed,budget)
    state,start,_,_=r.qualify(p)
    split,ids,smiles,l0,val=role_inputs(seed)
    source=read(p.scientific.parent/"source.json")
    scale=source["target_scales"]
    checked=[]
    for arm in ["S","N",*ARMS]:
        new=arm in ARMS
        if new:
            case=path(seed,budget,arm)
            origin=case/"trajectory"/f"round_{p.index:02d}"
            decision=directory(seed,budget)/f"{arm}.json"
            meta=read(decision)
            method="purellm_replay"
        else:
            origin=p.scientific if arm=="S" else p.numeric
            method=hist.METHOD if arm=="S" else "current_ivr"
        cfg=read(origin.parent/"source.json")
        check(all(source[k]==cfg[k] for k in ("training","target_scales","context_hash")),"source drift")
        prior,selection,labeled,pool=r.source_node(origin,seed,p.index,method,ids,val,state.labeled,state.pool)
        dest=origin.parent/f"round_{p.index+1:02d}"
        fit=r.source_node(dest,seed,p.index+1,method,ids,val,labeled,pool,transition=False)
        hist.v3.verify_files(dest,fit["files"])
        check(prior["fit"]==start["fit"] and start["fit"]["initialization_hash"]==fit["fit"]["initialization_hash"]
              and fit["fit"]["member"]==fit["fit"]["test_labels_used_for_fit_or_checkpoint_selection"]==0
              and fit["fit"]["train_rows"]==budget+32 and fit["fit"]["validation_rows"]==416
              and read(dest/"model/training_progress.json")["training_seed"]==source["training"]["seed"],
              "unmatched source, member, training RNG or validation")
        evidence={}
        if new:
            result=inspect_receipts(seed,budget,arm,case,origin,prior,selection,fit,dest,sha(decision),OUT/"contract.json")
            check(meta["ids"]==selection["outgoing_ids"] and cfg["source_receipt_sha256"]==sha(p.scientific/"fit_receipt.json")
                  and meta["summary"]["ordered_next_L"]==fit["labeled_ids_hash"]
                  and meta["summary"]["ordered_next_U"]==fit["pool_ids_hash"], "branch drift")
            evidence=dict(result=sha(case/"result.json"),intent=result["intent"],decision=result["decision"],
                          best_epoch=fit["fit"]["best_epoch"],epochs=fit["fit"]["epochs_run"],
                          peak_allocated_cuda_bytes=fit["training_timing"]["peak_allocated_cuda_bytes"])
        checked.append((arm,dest,fit,labeled,evidence))
    truth=development(split,ids,val)
    out=[row_metrics(seed,budget,"start",truth,scale,smiles,l0,val,p.scientific,start,state.labeled)]
    for arm,dest,fit,labeled,evidence in checked:
        out.append(dict(**row_metrics(seed,budget,arm,truth,scale,smiles,l0,val,dest,fit,labeled),**evidence))
    return out


def main():
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","verification runs on CPU")
    start=perf_counter()
    records=registry()
    check(read(ANCHORS)==acceptance() and read(OUT/"contract.json")==dict(**acceptance(),admission=sha(ANCHORS)),
          "run does not match CPU admission")
    full=not sys.argv[1:]
    budgets=BUDGETS if full else [int(sys.argv[1])]
    if full:
        check(read(OUT/"complete.json")==dict(run=sha(OUT/"contract.json"),
                groups={f"{s}_{b}":group(s,b) for s in SEEDS for b in BUDGETS})
              and len(list(OUT.glob("L*/seed_*/*/intent.json")))==45,"incomplete experiment")
    frame=public_features()
    rows=[]
    for b in budgets:
        check(read(pilot(b))==group(157,b),"pilot drift")
        for s in SEEDS:
            check(decide(frame,s,b)==[records[s,b,a] for a in ARMS],"decision failed to replay")
            rows.extend(verify_case(s,b))
            print("RECOMPUTED",s,b,flush=True)
    result=dict(run=sha(OUT/"contract.json"),verified=rows,source=sha(Path(__file__)))
    once(HERE/("verified.json" if full else f"stage{budgets[0]}.json"),result)
    print("VERIFIED",len(rows),round(perf_counter()-start,3),flush=True)


if __name__=="__main__":
    with threadpool_limits(2):
        main()
