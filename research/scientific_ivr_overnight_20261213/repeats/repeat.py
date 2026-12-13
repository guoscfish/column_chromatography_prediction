"""Frozen batch optimization repeats. No acquisition or changes to original model files."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter
import tempfile
from unittest.mock import patch
import shutil
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.qgeognn_al.active_learning_v2 import runner, sequential_runner as seq
from src.qgeognn_al.evaluation.point import point_metrics
from research.lmabo_adaptive_acquisition_20261209 import numerical_short_window as short
from research.scientific_ivr_complementarity_20261212 import revision_replay as replay
from research.scientific_ivr_complementarity_20261212.revision_replay import hist, orig, check, once, read, sha

cuda, stable = hist.cuda, seq.stable_hash
G = Path(os.environ["GPFS"])
R = Path(os.environ["R"])
HERE = Path(__file__).resolve().parent
OUTPUT = HERE/"output"
SOURCE = Path(os.environ["SOURCE"])
E = G/"numerical_al_v5_comprehensive_20261209/card_42058"
GPU = "GPU-8e00723b-d322-e0a4-6409-bfadc77bd4d6"
PARITY = R/"parity"/GPU/"hardware_parity.json"
METHOD = {"S":"scientific_purellm", "N":"current_ivr", "D":"purellm_replay",
          "S3N":"current_ivr", "S6N":"current_ivr"}
ERR = "combined_normalized_rmse"
SEEDS = [157,6101,887,2357,12203]
GROUPS = {365:["S","N","D"],461:["S","N","D"],557:["S","N","D"],653:["S3N","S6N"]}
CASES = {(r["seed"],r["target"],r["arm"]):r for r in read(HERE/"manifest.json")["cases"]}


def source(seed, target, arm):
    if target==653:
        return G/CASES[seed,target,arm]["source"]
    p = replay.paths(G,seed,target-32)
    d = p.revision/"b/rounds"/f"D-{seed}" if target==365 else p.output/"trajectory"
    return {"S":p.scientific.parent, "N":p.numeric.parent, "D":d}[arm]/f"round_{p.index+1:02d}"


def context(seed):
    return seq.SequentialSeedContext(seed,orig.admission.formal_partition(seed),OUTPUT/"contexts"/str(seed),orig.PREREG)


def load(ctx, target, arm):
    seed = ctx.seed
    frozen = CASES[seed,target,arm]
    node = source(seed,target,arm)
    k = (target-333)//32
    previous = node.parent/f"round_{k-1:02d}"
    anchor = read(node.parent/"source.json")
    root = stable(ctx.context_contract)
    check(sha(node/"fit_receipt.json")==frozen["fit_sha"] and anchor["context_hash"]==root
          and anchor["training"]==ctx.training_config(0) and anchor["target_scales"]==ctx.preprocessing["target_scales"],
          f"Training contract or source hash mismatch {node}")
    fit = read(node/"fit_receipt.json")
    prior = read(previous/"fit_receipt.json")
    sel = read(previous/"selection_receipt.json")
    reveal = read(previous/"reveal_receipt.json")
    check(fit["seed"]==prior["seed"]==sel["seed"]==reveal["seed"]==seed
          and fit["method"]==sel["method"]==METHOD[arm]
          and all(x["test_truth_access_count"]==0 for x in (fit,prior,sel,reveal))
          and fit["fit"]["member"]==0 and fit["active_labels"]==target and fit["round"]==k
          and fit["fit"]["test_labels_used_for_fit_or_checkpoint_selection"]==0
          and prior["active_labels"]==target-32 and prior["round"]==k-1
          and prior["fit"]["checkpoint_sha256"]==sel["acquisition_contract"]["source_checkpoint_sha256"]
          and sel["fit_receipt_sha256"]==sha(previous/"fit_receipt.json")
          and reveal["selection_receipt_sha256"]==sha(previous/"selection_receipt.json")
          and abs(fit["validation"][ERR]-frozen["nrmse"])<1e-10,
          f"Identity or receipt mismatch {node}")
    if target==653:
        check(fit["fit"]["checkpoint_sha256"]==frozen["checkpoint"],"Endpoint mismatch")
    else:
        check(prior["fit"]["checkpoint_sha256"]==frozen["origin"],"Foreign origin")
    def lu(path, row):
        l,u,v = (orig.phase_integrity.checked_array(path,row,name+"_indices")
                 for name in ("labeled","unlabeled","validation"))
        u0 = ctx.roles["u0"]
        check(np.array_equal(v,ctx.roles["validation"]) and len(v)==416
              and np.array_equal(l[:333],ctx.roles["l0"]) and len(l)==row["active_labels"]
              and stable(ctx.ids(l))==row["labeled_ids_hash"] and stable(ctx.ids(u))==row["pool_ids_hash"]
              and np.array_equal(np.sort(np.r_[l[333:],u]),np.sort(u0))
              and np.array_equal(u,u0[~np.isin(u0,l[333:])]), f"L/U mismatch {path}")
        return l,u
    prev, pool = lu(previous,prior)
    train, rest = lu(node,fit)
    ids = sel["outgoing_ids"]
    access = reveal["label_access"]
    check(len(ids)==len(set(ids))==32 and ctx.ids(train[-32:])==ids and np.array_equal(prev,train[:-32])
          and np.array_equal(rest,pool[~np.isin(pool,train[-32:])])
          and stable(ids)==reveal["selected_ids_ordered_hash"]==sel["acquisition_contract"]["selected_ids_ordered_hash"]
          and access["roles"]=="u0" and access["acquisitions_frozen"] and access["requested_rows"]==32
          and seq.ids_hash(ids)==access["requested_ids_hash"],f"Unverified fixed batch {node}")
    # Only IDs already bound to the audited member-0 fit are exposed to the label store.
    acquired = ctx.ids(train[333:])
    store = ctx.new_method_store()
    store.freeze_acquisitions(acquired)
    y = np.vstack((ctx.l0_truth,store.reveal(acquired,"after_acquisition_fit")))
    check(store.audit[-1]["roles"]=="u0" and store.audit[-1]["requested_rows"]==target-333,"Unexpected labels")
    orig.admission._verify_fit(node,ctx,root,train,y,fit)
    base = dict(seed=seed,target=target,arm=arm,fit0_sha256=frozen["fit_sha"],source=str(node.relative_to(G)),
                origin_ckpt=prior["fit"]["checkpoint_sha256"],selection_sha256=sha(previous/"selection_receipt.json"),
                reveal_sha256=sha(previous/"reveal_receipt.json"), L=fit["labeled_ids_hash"],U=fit["pool_ids_hash"],
                previous_L=prior["labeled_ids_hash"],previous_U=prior["pool_ids_hash"],
                batch=stable(ids), scale=anchor["target_scales"], context=root,
                member0_sha256=fit["fit"]["checkpoint_sha256"], test_truth_access_count=0,
                unlabeled_truth_count=0,api_calls=0,gradient_banks=0)
    return train,y,fit,base


def task_e(ctx,base):
    seed=ctx.seed
    root, repeat = E/"batch_utility", E/"utility_repeats"
    completed = read(root/"run_completion.json")
    prior = read(repeat/"contract.json")
    status = read(repeat/"complete.json")
    check(prior["primary_shard_sha256"]==sha(root/"run_completion.json")
          and prior["repeat_members"]==[1,2] and prior["hardware"]["packages"]==read(PARITY)["packages"]
          and prior["hardware"]["hardware_parity_sha256"]==sha(E.parent/"hardware"/prior["hardware"]["gpu_uuid"]/"hardware_parity.json")
          and status["data_sha256"]==sha(repeat/"repeat_outcomes.csv")
          and status["test_truth_access_count"]==completed["sealed_test_label_access_count"]==0
          and completed["pre_reveal_cohort_sha256"]==sha(root/"pre_reveal_cohort.json")
          and completed["run_contract_sha256"]==sha(root/"run_contract.json"),"Task E seal changed")
    branch=root/f"seed_{seed}/L333"
    state=read(branch/"menu.json")
    old=read(branch/"current_ivr/result.json")
    key=f"{seed}:333"
    check(sha(branch/"complete.json")==completed["completed_menu_receipts"][key]
          and sha(branch/"menu.json")==read(root/"pre_reveal_cohort.json")["menus"][key]==old["menu_sha256"]
          and sha(branch/"current_ivr/result.json")==read(branch/"complete.json")["arm_files"]["current_ivr"]
          and state["source"]["source_checkpoint_sha256"]==base["origin_ckpt"]
          and state["source"]["ordered_labeled_sha256"]==base["previous_L"]
          and state["source"]["ordered_pool_sha256"]==base["previous_U"]
          and stable(state["menu"]["current_ivr"]["ids"])==base["batch"]==old["selected_ids_sha256"]
          and old["outcome_checkpoint_sha256"]==base["member0_sha256"]
          and old["sealed_test_label_access_count"]==0,"Task E order or seed mismatch")
    rows = {int(r["member"]):r for r in csv.DictReader((repeat/"repeat_outcomes.csv").open())
            if int(r["seed"])==seed and int(r["source_budget"])==333 and r["arm"]=="current_ivr"}
    check(set(rows)=={0,1,2} and all(r["outcome_receipt_sha256"]==sha(branch/"current_ivr/result.json")
            for r in rows.values()), "Task E outcomes mismatch")
    return repeat/f"seed_{seed}/L333/current_ivr", rows, prior["hardware"]["gpu_uuid"]


def metric(ctx,runtime,fit):
    prediction = pd.read_csv(runtime/"predictions.csv.gz",dtype={"sample_id":str})
    check(prediction.sample_id.tolist()==ctx.ids(ctx.roles["validation"]) and fit["validation_rows"]==416
          and fit["prediction_rows"]==416 and fit["test_labels_used_for_fit_or_checkpoint_selection"]==0
          and sha(runtime/"best.pt")==fit["checkpoint_sha256"]
          and sha(runtime/"predictions.csv.gz")==fit["prediction_sha256"],"Bad development receipt")
    value = point_metrics(ctx.validation_truth,prediction[orig.admission.PREDICTIONS].to_numpy(dtype=np.float32),
                          ctx.preprocessing["target_scales"])
    check(value["all_outputs_finite"] and abs(value[ERR]-fit["best_validation_combined_normalized_rmse"])<2e-7,
          "Development score differs from checkpoint")
    return value


def refit(ctx,train,y,target,arm,m,runtime,method):
    return ctx.fit(method=method,round_index=(target-333)//32,labeled_indices=train,labeled_truth=y,
                   member=m,runtime=runtime,prediction_indices=ctx.roles["validation"])


def record(ctx,base,m,fit,metrics,gpu,kind):
    check(fit["initialization_seed"]==seq.initialization_seed(ctx.seed,m) and fit["train_rows"]==base["target"]
          and fit["member"]==m,"Wrong member or budget")
    return dict(**base,member=m,kind=kind,gpu=gpu,initialization=fit["initialization_seed"],
                initialization_hash=fit["initialization_hash"],training_seed=ctx.training_config(m)["seed"],
                fit_contract_hash=fit["fit_contract_hash"],checkpoint_sha256=fit["checkpoint_sha256"],
                training_seconds=fit["training_seconds"] if kind=="new" else 0,
                epochs=fit["epochs_run"],best_epoch=fit["best_epoch"],**metrics)


def replay_e(ctx,obj):
    train,y,_,base = obj
    root,rows,gpu=task_e(ctx,base)
    output=[]
    for m in (1,2):
        runtime=root/f"member_{m}"
        check(cuda.fit_recovery_status(runtime)=="complete","Task E partial")
        with tempfile.TemporaryDirectory() as temp, patch.object(runner,"train_source",side_effect=AssertionError("refit forbidden")):
            copy=Path(temp)/"copy"
            shutil.copytree(runtime,copy)
            fit=refit(ctx,train,y,365,"N",m,copy,"e2_repeat_current_ivr")
        scores=metric(ctx,runtime,fit)
        check(abs(scores[ERR]-float(rows[m][ERR]))<2e-7 and rows[m]["checkpoint_sha256"]==fit["checkpoint_sha256"],
              "Task E metric binding mismatch")
        output.append(record(ctx,base,m,fit,scores,gpu,"task_e"))
    return output


def batch(ctx,target):
    cases={arm:load(ctx,target,arm) for arm in GROUPS[target]}
    if target!=653:
        check(len({(x[-1]["origin_ckpt"],x[-1]["previous_L"],x[-1]["previous_U"]) for x in cases.values()})==1,
              "Different branch supports")
    return cases


def smoke():
    controls=[]
    for seed in SEEDS:
        ctx=context(seed)
        for target in GROUPS:
            cases=batch(ctx,target)
            for arm,(_,_,fit,base) in cases.items():
                controls.append(record(ctx,base,0,fit["fit"],fit["validation"],None,"member0"))
            if target==365 and seed in (157,2357):
                controls.extend(replay_e(ctx,cases["N"]))
            print("VERIFIED",seed,target,len(controls),flush=True)
    check(len(controls)==59,"Missing controls")
    once(OUTPUT/"controls.json",dict(rows=controls,manifest=sha(HERE/"manifest.json"),contract=sha(HERE/"CONTRACT.md")))
    print("PASS smoke: 55 frozen outcomes and 4 exact Task E repeats. Zero new trainings.")


def main():
    orig.check_inputs()
    hist.v3.verify_frozen_config(read(Path(os.environ["STAGE"])/"queue_contract.json"))
    _,packages=cuda.legacy_adapter().frozen_inputs()
    short.admitted_device(SOURCE,packages,GPU,PARITY)
    OUTPUT.mkdir(exist_ok=True)
    with threadpool_limits(2):
        smoke()


if __name__=="__main__":
    main()
