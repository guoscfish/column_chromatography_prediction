"""Post-hoc L365 and L397. Use frozen X, paired selection receipts, old banks and aggregate outcomes."""
import csv
import json
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from research.scientific_ivr_generalization_20261213.crossover import train as ref
from research.scientific_ivr_generalization_20261213.crossover.guard import check_step

read,sha,require,match=ref.read,ref.sha,ref.require,ref.match
ROOT=ref.HOME.parent/"crossover_repeats/output"


def compare(seed,budget):
    index={365:1,397:2}[budget]
    out=(ref.archive.GPFS/"scientific_ivr_overnight_20261213/s1n/results" if budget==365 else ref.OUT)
    part,route=ref.prefix(seed)
    ids=part.sample_id.astype(str).to_numpy()
    molecules=part.canonical_smiles.astype(str).to_numpy()
    valid=part.loc[part.role.eq("validation"),"canonical_index"].to_numpy(int)
    source,fit,l,u=route[index]
    require(len(l)==budget and len(u)==3330-budget,"wrong anchor")
    start=out/f"continuation/rounds/N-{seed}/round_{index:02d}"
    anchor,sel,lab,_=ref.archive.source_node(start,seed,index,"current_ivr",ids,valid,l,u)
    match(anchor,source_fit_receipt_sha256=sha(source/"fit_receipt.json"),fit=fit["fit"])
    artifact=start/"acquisition_artifacts"
    acquisition=read(artifact/"contract.json")
    if budget==397:
        check_step(anchor,sel,acquisition)
    else:
        ref.guard.prior.check_step(anchor,sel,acquisition)
        match(acquisition["audit"],candidate_rows=2965,reference_rows=2965,gradient_backend={"engine":"row"})
    ref.v3.verify_files(start,acquisition["files"])
    receipt=read(out/f"receipts/seed_{seed}_L{budget+32}.json")
    match(receipt,selection_sha256=sha(start/"selection_receipt.json"),acquisition=acquisition["audit"],
          test_truth_access_count=0,api_requests=0)
    labels={"S":route[index+1][2][budget:],"N":lab[budget:]}
    selections={"S":read(source/"selection_receipt.json"),"N":sel}
    batches={}
    for arm,picked in labels.items():
        require(len(picked)==len(set(picked))==32 and ids[picked].tolist()==selections[arm]["outgoing_ids"],
                "original B32 changed")
        positions=ref.v3.b32_positions(ids[picked].tolist(),ids[u].tolist()).tolist()
        require(np.array_equal(u[positions],picked),"batch positions changed")
        batches[arm]=positions
    config=ref.cuda.CONFIG["acquisition"]["gradient"]
    contract=read(out/f"contracts/seed_{seed}.json")
    key=dict(ordered_ids_hash=ref.orig.stable_hash(ids[np.r_[l,u]].tolist()),
             checkpoint_sha256=fit["fit"]["checkpoint_sha256"],
             mapping=[config["sketch_dimension"],seed+config["projection_seed_offset"]],
             code_sha256=sha(ref.cuda.STUDY/"gradients.py"),device_uuid=receipt["physical_gpu_uuid"].removeprefix("GPU-"),
             torch_version=contract["packages"]["torch"])
    cache=out/"gradient_cache"/(ref.orig.stable_hash(key)+".json")
    matrix=cache.with_suffix(".npy")
    match(read(cache),input=key,matrix_sha256=sha(matrix),backend={"engine":"row"})
    scale=read(source.parent/"source.json")["target_scales"]
    bank=np.load(matrix,allow_pickle=False)/np.array([scale["V1"],scale["V2"]])[None,:,None]
    require(bank.shape==(3330,2,512) and np.array_equal(bank,np.load(artifact/"gradient_bank.npy",allow_pickle=False)),
            f"different L{budget} bank")
    evaluator=ref.archive.BatchEvaluator(bank,budget,sorted(set(batches["S"]+batches["N"])))
    gain={a:evaluator(b) for a,b in batches.items()}
    old=receipt["acquisition"]["initial_risk"]-receipt["acquisition"]["final_risk"]
    require(old>0 and abs(gain["N"]-old)<1e-9,"N gain changed")
    seen=set(molecules[l])
    mols={a:set(molecules[sel]) for a,sel in labels.items()}
    group=read(ROOT/f"groups/L{budget+32}/seed_{seed}.json")
    require(group["run_sha"]==sha(ROOT/"run.json"),"unbound technical group")
    means={}
    for a in ("S","N"):
        rows=[r for r in group["rows"] if r["arm"]==a]
        require(sorted(r["member"] for r in rows)==[0,1,2] and all(
            r["origin_ckpt"]==fit["fit"]["checkpoint_sha256"] and r["previous_L"]==fit["labeled_ids_hash"]
            and r["previous_U"]==fit["pool_ids_hash"] and r["batch"]==ref.orig.stable_hash(ids[labels[a]].tolist())
            and r["test_truth_access_count"]==r["unlabeled_truth_count"]==0 for r in rows),"wrong membership")
        means[a]=mean(r["combined_normalized_rmse"] for r in rows)
    return dict(seed=seed,start=budget,S_gain=gain["S"],N_gain=gain["N"],S_over_N_gain=gain["S"]/gain["N"],
          S_molecules=len(mols["S"]),N_molecules=len(mols["N"]),
          S_unseen_molecules=len(mols["S"]-seen),N_unseen_molecules=len(mols["N"]-seen),
          S_three_members=means["S"],N_three_members=means["N"],N_minus_S=means["N"]-means["S"],
          N_receipt_gain=old,N_gain_replay_abs_error=abs(gain["N"]-old),bank_sha256=sha(cache))


def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    start=perf_counter()
    with threadpool_limits(2):
        rows=[compare(s,int(sys.argv[1])) for s in ref.SEEDS]
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    print(json.dumps(dict(cpu_seconds=perf_counter()-start,new_gradient_banks=0,fits=0,api=0,
                          response_labels=0,seeds=list(ref.SEEDS))),file=sys.stderr)


if __name__=="__main__":
    main()
