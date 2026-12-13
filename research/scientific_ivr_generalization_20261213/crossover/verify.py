"""On CPU verify each actual source, the new IVR batch, training and development metrics."""
import argparse
from pathlib import Path
import json
import os
import numpy as np
from threadpoolctl import threadpool_limits
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore
from src.qgeognn_al.evaluation.point import point_metrics
from src.qgeognn_al.resources import SOURCE_DATA
from . import train as run
from .train import OUT,SEEDS,HERE,GPUS,BRIDGES,read,once,sha,require,match,archive,orig,v3,v4,cuda
from .guard import check_step


def validate(seed,packages):
    part,route=run.prefix(seed)
    ids=part.sample_id.astype(str).to_numpy()
    path,anchor,l,u=route[2]
    dev=part.loc[part.role.eq("validation"),"canonical_index"].to_numpy(int)
    base=read(path.parent/"source.json")
    proof=OUT/"audit"/f"seed_{seed}.json"
    admission=read(proof)
    match(admission,seed=seed,status="PASS",training=base["training"],target_scales=base["target_scales"],
          task_d_sha256=sha(run.TASK/"contract.json"),prefix=read(HERE/"origins.json")[str(seed)])
    for filename,digest in admission["files"].items():
        require(sha(HERE/filename)==digest,"changed admission code")
    source_hash=sha(path/"fit_receipt.json")
    contract=OUT/"contracts"/f"seed_{seed}.json"
    match(read(contract),seed=seed,start_round=2,terminal_round=3,budgets=[397,429],main_fit_cap=1,
          test_truth_access_count=0,api_requests=0,prefix_admission_sha256=sha(proof),packages=packages,
          source_receipt_sha256=source_hash,method="current_ivr",
          gradient_configuration=cuda.CONFIG["acquisition"]["gradient"])
    origin=OUT/"continuation/rounds"/f"N-{seed}"/"round_02"
    dest=origin.parent/"round_03"
    match(read(origin.parent/"source.json"),source_receipt_sha256=source_hash,source_origin="scientific_L397",
          training=base["training"],target_scales=base["target_scales"],context_hash=base["context_hash"])
    before,sel,next_l,next_u=archive.source_node(origin,seed,2,"current_ivr",ids,dev,l,u)
    match(before,source_fit_receipt_sha256=source_hash,fit=anchor["fit"],reused_stage_a=True)
    artifact=origin/"acquisition_artifacts"
    acq=read(artifact/"contract.json")
    check_step(before,sel,acq)
    v3.verify_files(origin,acq["files"])
    after=archive.source_node(dest,seed,3,"current_ivr",ids,dev,next_l,next_u,transition=False)
    for node,row in ((origin,before),(dest,after)):
        v3.verify_files(node,row["files"])
    match(after,reused_stage_a=False,active_labels=429)
    fit=after["fit"]
    match(fit,member=0,train_rows=429,validation_rows=416,test_labels_used_for_fit_or_checkpoint_selection=0,
          initialization_hash=anchor["fit"]["initialization_hash"],initialization_seed=anchor["fit"]["initialization_seed"])
    match(read(dest/"model/training_progress.json"),training_seed=base["training"]["seed"])
    file=f"seed_{seed}_L429.json"
    intent=read(OUT/"intents"/file)
    receipt=OUT/"receipts"/file
    res=read(receipt)
    slot=GPUS.index(intent["physical_gpu_uuid"])
    match(intent,contract_sha256=sha(contract),source_fit_receipt_sha256=sha(origin/"fit_receipt.json"),
          bridge_sha256=BRIDGES[slot])
    match(res,**intent,seed=seed,budget=429,test_truth_access_count=0,api_requests=0,development=after["validation"],
          acquisition=acq["audit"],selection_sha256=sha(origin/"selection_receipt.json"),
          reveal_sha256=sha(origin/"reveal_receipt.json"),fit_receipt_sha256=sha(dest/"fit_receipt.json"),
          checkpoint_sha256=fit["checkpoint_sha256"],labeled_ids_hash=after["labeled_ids_hash"],
          pool_ids_hash=after["pool_ids_hash"],selection_wall_seconds=sel["elapsed_seconds"],
          fit_wall_seconds=after["fit_wall_seconds"])
    config=cuda.CONFIG["acquisition"]["gradient"]
    key=dict(ordered_ids_hash=orig.stable_hash(ids[np.r_[l,u]].tolist()),
             checkpoint_sha256=anchor["fit"]["checkpoint_sha256"],
             mapping=[config["sketch_dimension"],seed+config["projection_seed_offset"]],
             code_sha256=sha(cuda.STUDY/"gradients.py"),device_uuid=GPUS[slot].removeprefix("GPU-"),
             torch_version=packages["torch"])
    cache=OUT/"gradient_cache"/(orig.stable_hash(key)+".json")
    matrix=cache.with_suffix(".npy")
    match(read(cache),input=key,matrix_sha256=sha(matrix),backend={"engine":"row"})
    scale=base["target_scales"]
    bank=np.load(matrix,allow_pickle=False)/np.array([scale["V1"],scale["V2"]])[None,:,None]
    require(bank.shape==(3330,2,512) and np.array_equal(bank,np.load(artifact/"gradient_bank.npy",allow_pickle=False)),
            "gradient support drift")
    replay=v4.select_gradient_ivr(bank,l,u)
    require(ids[replay["selected_canonical_indices"]].tolist()==sel["outgoing_ids"] and
            all(np.isclose(replay["audit"][k],acq["audit"][k],rtol=1e-10,atol=1e-10)
                for k in ("initial_risk","final_risk")),"IVR replay drift")
    # These labels are requested only after binding the irreversible B32 and both fit receipts.
    store=RestrictedLabelStore(SOURCE_DATA,part)
    truth=store.reveal(ids[dev].tolist(),"initial_fit")
    require(len(store.audit)==1 and store.audit[0]["roles"]=="validation","unexpected target role")
    for location,model in ((path,anchor),(origin,before),(route[3][0],route[3][1]),(dest,after)):
        pred=orig.phase_integrity.checked_array(location,model,"validation_predictions")
        metrics=point_metrics(truth,pred,scale)
        require(metrics["all_outputs_finite"] and all(np.isclose(v,model["validation"][k],rtol=0,atol=2e-7)
             for k,v in metrics.items()),"metric drift")
    return dict(**res,receipt=sha(receipt),original_source_sha256=source_hash,training_seconds=fit["training_seconds"],
                S_metrics=route[3][1]["validation"],S_reference_sha256=sha(route[3][0]/"fit_receipt.json"),
                b32_sha256=acq["selected_ids_ordered_hash"],bank_receipt_sha256=sha(cache),
                common_rows=len(set(next_l[397:])&set(route[3][2][397:])),verified=True)


def main():
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(2):
        packages=run.environment()
        rows=[validate(s,packages) for s in ((157,) if args.pilot else SEEDS)]
    if args.pilot:
        once(OUT/"pilot.json",rows[0])
    else:
        require(rows[0]==read(OUT/"pilot.json"),"pilot drift")
        require(len(list((OUT/"gradient_cache").glob("*.json")))==5 and
                len(list((OUT/"continuation").rglob("model/fit_audit.json")))==5,
                "wrong bank or fit count")
    print(json.dumps(dict(status="PASS",rows=rows),sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
