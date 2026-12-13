"""CPU replay of the real SSN source, each new current-U intervention and retrained endpoint."""
from argparse import ArgumentParser
from pathlib import Path
import json
import os

import numpy as np
from threadpoolctl import threadpool_limits
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.resources import SOURCE_DATA
from . import train as run
from .train import OUT,HOME,GPUS,BRIDGES,orig,read,once,sha,require,match,cross,v4,cuda,s1
from .guard import START,END,BUDGETS,SEEDS,check_step


def checked_bank(seed,gpu,source,l,u,ids,scale,packages,artifact):
    config=cuda.CONFIG["acquisition"]["gradient"]
    key=dict(ordered_ids_hash=orig.stable_hash(ids[np.r_[l,u]].tolist()),
             checkpoint_sha256=source["fit"]["checkpoint_sha256"],
             mapping=[config["sketch_dimension"],seed+config["projection_seed_offset"]],
             code_sha256=sha(cuda.STUDY/"gradients.py"),device_uuid=gpu.removeprefix("GPU-"),
             torch_version=packages["torch"])
    cache=OUT/"gradient_cache"/(orig.stable_hash(key)+".json")
    matrix=cache.with_suffix(".npy")
    match(read(cache),input=key,matrix_sha256=sha(matrix),backend={"engine":"row"})
    bank=np.load(matrix,allow_pickle=False)/np.array([scale["V1"],scale["V2"]])[None,:,None]
    require(bank.shape==(3330,2,512) and np.isfinite(bank).all() and
            np.array_equal(bank,np.load(artifact/"gradient_bank.npy",allow_pickle=False)),"bank changed")
    return bank,sha(cache)


def verify(seed,packages,end):
    sealed,node,anchor,l,u,dev=run.origin(seed,packages)
    split=orig.admission.formal_partition(seed)
    ids=split.sample_id.astype(str).to_numpy()
    source0=read(node.parent/"source.json")
    prefix=OUT/f"audit/seed_{seed}.json"
    match(read(prefix),status="PASS",seed=seed,gate_sha256=sha(HOME/"gate.json"),
          checkpoint=sealed["checkpoint_sha256"],fit_receipt=sealed["fit_receipt_sha256"],
          receipt=sealed["receipt"],prior_gpu=sealed["physical_gpu_uuid"],
          target_scales=source0["target_scales"],training=source0["training"],
          ordered_L=anchor["labeled_ids_hash"],ordered_U=anchor["pool_ids_hash"])
    device=read(OUT/f"devices/seed_{seed}.json")
    slot=device["slot"]
    gpu=GPUS[slot]
    match(device,gpu=gpu,seed=seed,bridge=BRIDGES[slot],gate=sha(HOME/"gate.json"),
          source_receipt_sha256=sealed["fit_receipt_sha256"])
    contract=OUT/f"contracts/seed_{seed}.json"
    match(read(contract),seed=seed,start_round=START,terminal_round=END,budgets=list(BUDGETS[START:]),
          main_fit_cap=END-START,method="current_ivr",prefix_admission_sha256=sha(prefix),packages=packages,
          source_receipt_sha256=sealed["fit_receipt_sha256"],test_truth_access_count=0,api_requests=0,
          gradient_configuration=cuda.CONFIG["acquisition"]["gradient"])
    root=OUT/f"continuation/rounds/N-{seed}"
    match(read(root/"source.json"),source_receipt_sha256=sealed["fit_receipt_sha256"],
          source_origin="scientific_L397_then_current_ivr_L429",target_scales=source0["target_scales"],
          training=source0["training"],context_hash=source0["context_hash"])
    store=RestrictedLabelStore(SOURCE_DATA,split)
    truth=store.reveal(ids[dev].tolist(),"initial_fit")
    require(len(store.audit)==1 and store.audit[0]["roles"]=="validation","bad post-hoc support")
    scale=source0["target_scales"]
    results=[]
    for i in range(START,end+1):
        path=root/f"round_{i:02d}"
        node_data=cross.archive.source_node(path,seed,i,"current_ivr",ids,dev,l,u,transition=i<end)
        row=node_data[0] if i<end else node_data
        match(row,reused_stage_a=i==START)
        cross.v3.verify_files(path,row["files"])
        f=row["fit"]
        match(f,member=0,train_rows=len(l),validation_rows=416,test_labels_used_for_fit_or_checkpoint_selection=0,
              initialization_hash=anchor["fit"]["initialization_hash"],initialization_seed=anchor["fit"]["initialization_seed"])
        pred=orig.phase_integrity.checked_array(path,row,"validation_predictions")
        metrics=point_metrics(truth,pred,scale)
        require(metrics["all_outputs_finite"] and all(np.isclose(v,row["validation"][k],rtol=0,atol=2e-7)
                    for k,v in metrics.items()),"development scores changed")
        if i==START:
            match(row,source_fit_receipt_sha256=sealed["fit_receipt_sha256"],fit=anchor["fit"])
            require(all(np.isclose(v,anchor["validation"][k],rtol=0,atol=2e-7) for k,v in metrics.items()),
                    "wrong restored SSN anchor")
        else:
            match(read(path/"model/training_progress.json"),training_seed=source0["training"]["seed"])
            file=f"seed_{seed}_L{BUDGETS[i]}.json"
            receipt=OUT/"receipts"/file
            data=read(receipt)
            intent=read(OUT/"intents"/file)
            match(intent,contract_sha256=sha(contract),source_fit_receipt_sha256=sha(previous/"fit_receipt.json"),
                  physical_gpu_uuid=gpu,bridge_sha256=BRIDGES[slot])
            match(data,**intent,seed=seed,budget=BUDGETS[i],development=row["validation"],acquisition=acq["audit"],
                  fit_receipt_sha256=sha(path/"fit_receipt.json"),checkpoint_sha256=f["checkpoint_sha256"],
                  selection_sha256=sha(previous/"selection_receipt.json"),reveal_sha256=sha(previous/"reveal_receipt.json"),
                  labeled_ids_hash=row["labeled_ids_hash"],pool_ids_hash=row["pool_ids_hash"],
                  fit_wall_seconds=row["fit_wall_seconds"],selection_wall_seconds=selection["elapsed_seconds"],
                  diagnostic_wall_seconds=row["diagnostic_wall_seconds"],api_requests=0,test_truth_access_count=0)
            results.append(dict(**data,receipt=sha(receipt),verified=True,bank_receipt_sha256=bank_sha,
                                b32_sha256=acq["selected_ids_ordered_hash"],training_seconds=f["training_seconds"]))
        if i<end:
            previous=path
            _,selection,l1,u1=node_data
            artifact=path/"acquisition_artifacts"
            acq=read(artifact/"contract.json")
            check_step(row,selection,acq)
            cross.v3.verify_files(path,acq["files"])
            bank,bank_sha=checked_bank(seed,gpu,row,l,u,ids,scale,packages,artifact)
            replay=v4.select_gradient_ivr(bank,l,u)
            require(ids[replay["selected_canonical_indices"]].tolist()==selection["outgoing_ids"]
                    and all(np.isclose(replay["audit"][k],acq["audit"][k],rtol=1e-10,atol=1e-10)
                          for k in ("initial_risk","final_risk")),"ordered IVR replay failed")
            l,u=l1,u1
    return results


def main():
    require(os.environ["CUDA_VISIBLE_DEVICES"]=="","CPU audit only")
    parser=ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(2):
        packages=run.environment()
        meta=run.gate(packages)
        if args.pilot:
            pilot,=verify(157,packages,START+1)
            once(OUT/"pilot.json",pilot)
            print("PASS 157 L461 verified",sha(OUT/"pilot.json"),flush=True)
        else:
            rows={str(s):verify(s,packages,END) for s in SEEDS}
            require(rows["157"][0]==read(OUT/"pilot.json"),"pilot changed")
            require(len(list((OUT/"gradient_cache").glob("*.json")))==35
                    and len(list((OUT/"continuation").rglob("model/fit_audit.json")))==35,"unexpected fits or banks")
            print(json.dumps(dict(status="PASS",gate=meta,rows=rows),allow_nan=False,sort_keys=True))


if __name__=="__main__":
    main()
