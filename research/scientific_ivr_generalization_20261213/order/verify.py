"""Post-fit CPU audit on validation only. Recover no individual targets."""
import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from src.qgeognn_al.active_learning_v2.protocol import RestrictedLabelStore
from src.qgeognn_al.resources import SOURCE_DATA
from src.qgeognn_al.evaluation.point import point_metrics
from .design import SEEDS, ARMS, require
from .replay import OUTPUT, archive, read, sha, old_origin
from .train import inputs, GPU, orig, hist


def history(dest, fit, config):
    with (dest/"model/history.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    scores = [float(r["validation_selection_score"]) for r in rows]
    losses = [float(r["train_loss"]) for r in rows]
    best = int(np.argmin(scores))+1
    require([int(r["epoch"]) for r in rows] == list(range(1,len(rows)+1))
            and np.isfinite(scores+losses).all() and best == fit["best_epoch"]
            and np.isclose(min(scores),fit["best_validation_combined_normalized_rmse"],atol=2e-7,rtol=0)
            and len(rows)==fit["epochs_run"]==min(best+config["patience"],config["maximum_epochs"]),
            "history and early stopping differ")
    return np.array([losses,scores])


def first_shift(v):
    diff = np.flatnonzero(v)
    return int(diff[0])+1 if diff.size else None


def group_error(seed, split, indices, truth, predictions, scale, picked):
    # Use exactly the same post-hoc stratum as the original coverage study.
    smiles = split.canonical_smiles.to_numpy()
    is_s = np.isin(smiles[indices],smiles[picked["S"]])
    is_n = np.isin(smiles[indices],smiles[picked["N"]])
    errors = {}
    for key,pred in predictions.items():
        residual = truth.astype(float)-pred[:,[1,4]].astype(float)
        errors[key] = np.square(residual/np.array([scale[k] for k in ("V1","V2")])).mean(axis=1)
    tail = np.zeros(len(indices),dtype=bool)
    tail[np.argsort(-errors["initial"],kind="stable")[:42]] = True
    subset = tail & is_s & ~is_n
    output = []
    for group,mask in (("tail_S_only",subset),("other_than_tail_S_only",~subset),("all",np.ones_like(subset))):
        row = dict(seed=seed,group=group,n=int(mask.sum()),**{k:float(v[mask].sum()) for k,v in errors.items()})
        for prefix in ("original","ascending"):
            for suffix in ("","prime"):
                left,right = (f"{prefix}_{arm}{suffix}" for arm in ("S","N"))
                row[f"{prefix}_N_minus_S{suffix}"] = row[right]-row[left]
                row[f"{prefix}_S_better{suffix}"] = int((errors[left][mask]<errors[right][mask]).sum())
        if seed==6101 and group=="tail_S_only":
            require(row["n"]==11 and np.allclose([row[k] for k in ("initial","original_S","original_N")],
                    [158.902637726879,39.905240730668616,179.9080021661836],atol=1e-9,rtol=0),
                    "historical tail drift")
        output.append(row)
    return output


def verify_seed(seed, bindings):
    p = archive.paths(archive.GPFS,seed,333)
    split = orig.admission.formal_partition(seed)
    ids = split.sample_id.astype(str).to_numpy()
    labeled,pool,valid = (split.loc[split.role.eq(r),"canonical_index"].to_numpy(int)
                           for r in ("l0","u0","validation"))
    require(tuple(map(len,(labeled,pool,valid)))==(333,2997,416),"split changed")
    anchor = read(p.scientific/"fit_receipt.json")
    source = read(p.scientific.parent/"source.json")
    train = source["training"]
    require(train["batch_size"]==2048 and train["seed"]==seed+3000017
            and train["shuffle"]=="deterministic_each_epoch" and not train["test_during_training"],
            "training schedule changed")
    scale = source["target_scales"]
    checked = orig.phase_integrity.checked_array
    predictions = {"initial":checked(p.scientific,anchor,"validation_predictions")}
    records = {"initial":anchor}
    selected,receipts,trajectories = {},{},[]
    for arm in ARMS:
        d,digest = bindings[seed,arm]
        directory = OUTPUT/f"seed_{seed}"/arm
        result,intent = (read(directory/n) for n in ("result.json","intent.json"))
        require(all(result[k]==v for k,v in intent.items()) and intent["contract_sha256"]==sha(OUTPUT/"contract.json")
                and intent["decision_sha256"]==digest and result["seed"]==seed and result["arm"]==arm
                and result["physical_gpu_uuid"]==GPU and result["test_truth_access_count"]==0
                and result["api_requests"]==result["new_gradient_banks"]==0, "broken result binding")
        receipts[arm] = result
        histories,details,old_fit = {},{},None
        for kind,origin in (("original",old_origin(p,arm)),("ascending",directory/"trajectory/round_00")):
            name = f"{kind}_{arm}"
            ordered = kind=="ascending"
            bound = read(origin.parent/"source.json")
            require(all(bound[k]==source[k] for k in ("target_scales","training","context_hash")),
                    "changed training source")
            if ordered:
                require(bound["source_receipt_sha256"]==sha(p.scientific/"fit_receipt.json") and
                        bound["options"]==dict(outgoing_ids=d["batch_ids"],source_sha256=digest)
                        and intent["selection_sha256"]==sha(origin/"selection_receipt.json")
                        and intent["reveal_sha256"]==sha(origin/"reveal_receipt.json"), "wrong provenance")
            expected = pool[d["batch"] if ordered else d["positions_before"]]
            method = "purellm_replay" if ordered or arm.endswith("prime") else hist.METHOD if arm=="S" else "current_ivr"
            before,choice,l1,u1 = archive.source_node(origin,seed,0,method,ids,valid,labeled,pool)
            require(before["fit"]==anchor["fit"] and choice["outgoing_ids"]==ids[expected].tolist()
                    and np.array_equal(l1,np.r_[labeled,expected])
                    and np.array_equal(u1,np.delete(pool,d["batch"])), "changed ordered L/U or checkpoint")
            if ordered:
                require(np.array_equal(np.sort(selected[arm]),np.sort(expected))
                        and np.array_equal(expected,pool[sorted(d["positions_before"])]), "batch drift")
            else:
                selected[arm] = expected
            dest = origin.parent/"round_01"
            row = archive.source_node(dest,seed,1,method,ids,valid,l1,u1,transition=False)
            hist.v3.verify_files(dest,row["files"])
            f = row["fit"]
            progress = read(dest/"model/training_progress.json")
            require(not row["reused_stage_a"] and f["train_rows"]==365 and f["validation_rows"]==416
                    and f["member"]==f["test_labels_used_for_fit_or_checkpoint_selection"]==0
                    and all(f[k]==anchor["fit"][k] for k in ("initialization_hash","initialization_seed"))
                    and f["train_ids_hash"]==d["set_L365_sha256"] and progress["training_seed"]==train["seed"]
                    and row["labeled_ids_hash"]==d["new_L365_sha256" if ordered else "old_L365_sha256"]
                    and row["pool_ids_hash"]==d["U2965_sha256"], "changed fit identity")
            if ordered:
                require(f["fit_contract_hash"]!=old_fit["fit_contract_hash"]
                        and result["metrics"]==row["validation"] and result["checkpoint"]==f["checkpoint_sha256"]
                        and result["fit_sha256"]==sha(dest/"fit_receipt.json")
                        and result["fit_seconds"]==row["fit_wall_seconds"]
                        and result["training_seconds"]==row["training_timing"]["training_validation_checkpoint_seconds"],
                        "detached sorted result")
            else:
                require(sha(dest/"fit_receipt.json")==d["old_fit_sha256"],"original fit changed")
                old_fit = f
            records[name] = row
            predictions[name] = checked(dest,row,"validation_predictions")
            histories[kind] = history(dest,f,train)
            for k in ("epochs_run","best_epoch","checkpoint_state_hash","fit_contract_hash"):
                details[kind+"_"+k]=f[k]
        a,b = histories.values()
        shortest = min(a.shape[1],b.shape[1])
        diff = b[:,:shortest]-a[:,:shortest]
        trajectories.append(dict(seed=seed,arm=arm,moved=d["moved"],training_seed=train["seed"],
             initialization_seed=old_fit["initialization_seed"],initialization_hash=old_fit["initialization_hash"],
             first_loss_difference=first_shift(diff[0]),first_score_difference=first_shift(diff[1]),
             delta_loss_epoch1=float(diff[0,0]),delta_score_epoch1=float(diff[1,0]),
             delta_score_epoch10=float(diff[1,9]),delta_score_epoch100=float(diff[1,99]),**details))
    store = RestrictedLabelStore(SOURCE_DATA,split)
    truth = store.reveal(ids[valid].tolist(),"initial_fit")
    require(len(store.audit)==1 and store.audit[0]["roles"]=="validation","unexpected post-hoc labels")
    metrics = {}
    for name,prediction in predictions.items():
        result = point_metrics(truth,prediction,scale)
        require(result["all_outputs_finite"] and all(np.isclose(val,records[name]["validation"][k],
                rtol=0,atol=2e-7) for k,val in result.items()), "validation score mismatch")
        metrics[name] = result
    return dict(seed=seed,development=group_error(seed,split,valid,truth,predictions,scale,selected),
                metrics=metrics,receipts=receipts,trajectories=trajectories)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    start = perf_counter()
    bindings,meta = inputs()
    require(read(OUTPUT/"contract.json")==meta and read(OUTPUT/"pilot.json")==
            {arm:sha(OUTPUT/"seed_157"/arm/"result.json") for arm in ARMS},"contract or pilot changed")
    if not args.pilot:
        require(len(list(OUTPUT.glob("seed_*/*/trajectory/round_01/model/fit_audit.json")))==20,
                "fit count changed")
    results = [verify_seed(s,bindings) for s in ((157,) if args.pilot else SEEDS)]
    print(json.dumps(dict(status="PASS",source=meta,results=results,
                     elapsed_seconds=perf_counter()-start),sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
