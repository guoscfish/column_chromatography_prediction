"""Qualified GPU transition for one accepted Scientific Sol/max proposal."""
from pathlib import Path
import os
import time
from types import SimpleNamespace

import numpy as np

from sol_state import (BRIDGE, END, FORMAL, GPFS, GPU, ROOT, ROUTE, check, cuda, hist, once,
                       orig, prior, read, receipt_path, sha, trajectory, transport)
from stage_first import job_id


def prepare(seed,root):
    p = prior.paths(GPFS,seed,333)
    stage = read(Path(os.environ["STAGE"])/"queue_contract.json")
    hist.v3.verify_frozen_config(stage)
    context = hist.seq.SequentialSeedContext(seed,orig.admission.formal_partition(seed),root/"context",orig.PREREG)
    anchor_root = FORMAL/"trajectories"
    admitted = hist.v4.admit_origin(SimpleNamespace(anchor_root=anchor_root),context,"common",0,stage)
    archived = read(p.scientific/"fit_receipt.json")
    anchor = read(p.scientific.parent/"source.json")
    check(admitted["fit"]==archived["fit"]
          and anchor["source_receipt_sha256"]==admitted["source_receipt_sha256"]
          and anchor["training"]==context.training_config(0)
          and anchor["context_hash"]==orig.stable_hash(context.context_contract)
          and anchor["target_scales"]==context.preprocessing["target_scales"], "L333 training or scaling drift")
    admitted = dict(**{k:admitted[k] for k in ("fit","labeled","pool","checkpoint")},origin=ROUTE,
                    source_receipt_sha256=sha(p.scientific/"fit_receipt.json"))
    return p,context,anchor_root,admitted,archived


def start(seed,root,prepared):
    p,context,anchor_root,admitted,_ = prepared
    state = orig.ScientificTrajectory(hist.METHOD,context,root,anchor_root,admitted,0,{})
    start_fit = state.fit_current()
    check(start_fit["fit"]==admitted["fit"],"anchor did not preserve original model")
    once(state.directory/"llm_state.json",read(p.scientific/"llm_state.json"))
    return state,start_fit


def run(seed,index,stage,decision,receipt,prepared,packages):
    p,context,_,admitted,archived = prepared
    root = trajectory(seed)
    contract = root/"contract.json"
    once(contract,dict(route=ROUTE,method=hist.METHOD,seed=seed,mode="independent scientific trajectory",
                       model=transport.MODEL,effort=transport.EFFORT,key_slot=transport.KEY_SLOT,
                       wire_mode=transport.WIRE_MODE,physical_gpu_uuid=GPU,bridge_sha256=sha(BRIDGE),
                       budgets=[333,365],score_sha256=sha(Path(os.environ["PAIR"])/"scores"/f"{seed}.json"),
                       initial_request_sha256=sha(p.request),
                       source_fit_sha256=admitted["source_receipt_sha256"],packages=packages,
                       training=context.training_config(0),target_scales=context.preprocessing["target_scales"],
                       maximum_main_fits=END,maximum_repairs_per_proposal=1,new_gradient_banks=0,
                       test_truth_access_count=0,task_d_contract_sha256=sha(p.task/"contract.json"),
                       code={f.name:sha(f) for f in (Path(__file__), Path(__file__).with_name("sol_state.py"),
                              Path(__file__).with_name("stage_first.py"),Path(transport.__file__),
                              Path(hist.__file__),Path(orig.__file__),Path(orig.llm.__file__),Path(hist.v4.__file__))}))
    state,anchor = start(seed,root,prepared)
    check(all(np.isclose(anchor["validation"][k],v,rtol=0,atol=2e-7) for k,v in archived["validation"].items()),
          "GPU anchor predictions differ from Task D")
    state.restore(index)
    check(state.round==index,"incomplete trajectory prefix")
    anchor = state.fit_current()
    check(stage.binding["checkpoint_sha256"]==anchor["fit"]["checkpoint_sha256"]
          and stage.binding["seed"]==seed and stage.binding["round"]==index
          and decision.canonical_ids==receipt["canonical_ids"] and receipt["route"]==ROUTE,
          "accepted proposal detached from Sol state")
    hist.v3.b32_positions(decision.canonical_ids,context.ids(state.pool))
    source_node = state.directory
    next_node = root/f"round_{index+1:02d}"
    intent = root/f"intent_r{index}.json"
    if not (next_node/"fit_receipt.json").exists():
        check(cuda.fit_recovery_status(next_node/"model")!="partial",
              "partial fit requires resource review before any further fitting")
        check(time.time()+180 < int(os.environ.get("DEADLINE",int(time.time())+3600)),
              "insufficient lease to fit another step")
    else:
        check(intent.is_file() and (source_node/"reveal_receipt.json").is_file(),"orphan fit")
    accepted = ROOT/"outbox"/job_id(seed,index)/"accepted_proposal.json"
    check(read(accepted)==receipt, "accepted proposal changed")
    once(intent,dict(contract_sha256=sha(contract),accepted_sha256=sha(accepted),round=index,
                     source_fit_receipt_sha256=sha(source_node/"fit_receipt.json"),
                     ordered_batch_sha256=orig.stable_hash(decision.canonical_ids)))
    # Task D uses a round-3 stop and the historical continuation seals a numeric
    # fork at round 6. Keep the same operations, without either study's scheduler.
    executed,memory = orig._finalize(state,stage,anchor,decision,receipt)
    check(executed["final_ids"]==decision.canonical_ids and memory==hist.llm.memory_after_final(
          stage,decision,decision.canonical_ids),"wrong batch or M2 memory")
    selected = state.select(anchor)
    check(selected["outgoing_ids"]==decision.canonical_ids,"selection must equal the accepted Sol proposal")
    state.reveal_next(selected)
    fit = state.fit_current()
    state.verify_fit(fit)
    check(not fit["reused_stage_a"] and fit["active_labels"]==333+32*(index+1)
          and fit["test_truth_access_count"]==0 and fit["fit"]["validation_rows"]==416
          and fit["fit"]["test_labels_used_for_fit_or_checkpoint_selection"]==0, "invalid refit")
    orig.admission._verify_fit(next_node,context,orig.stable_hash(context.context_contract),state.labeled,state.truth,fit)
    once(next_node/"memory.json",memory)
    previous = transport.FrozenState(**read(source_node/"llm_state.json"))
    feedback = orig._feedback(state,stage,decision,decision.canonical_ids)
    once(next_node/"observed_feedback.json",feedback)
    if not (next_node/"llm_state.json").exists():
        orig._update_state(state,p.data,previous,fit,feedback)
    current = read(next_node/"llm_state.json")
    check(current["history"]==[*previous.history,feedback] and current["checkpoint"]==fit["fit"]["checkpoint_sha256"]
          and current["round"]==index+1 and current["seed"]==seed,"invalid next Scientific snapshot")
    summary = dict(seed=seed,round=index+1,budget=fit["active_labels"],model=transport.MODEL,effort=transport.EFFORT,
                   physical_gpu_uuid=GPU,bridge_sha256=sha(BRIDGE),contract_sha256=sha(contract),
                   accepted_sha256=sha(accepted),ordered_batch_sha256=orig.stable_hash(decision.canonical_ids),
                   source_checkpoint_sha256=anchor["fit"]["checkpoint_sha256"],
                   selection_sha256=sha(source_node/"selection_receipt.json"),
                   reveal_sha256=sha(source_node/"reveal_receipt.json"),intent_sha256=sha(intent),
                   snapshot_sha256=sha(next_node/"llm_state.json"),memory_sha256=sha(next_node/"memory.json"),
                   fit_receipt_sha256=sha(next_node/"fit_receipt.json"),checkpoint_sha256=fit["fit"]["checkpoint_sha256"],
                   labeled_ids_hash=fit["labeled_ids_hash"],pool_ids_hash=fit["pool_ids_hash"],development=fit["validation"],
                   fit_wall_seconds=fit["fit_wall_seconds"],diagnostic_wall_seconds=fit["diagnostic_wall_seconds"],
                   training_seconds=fit["training_timing"]["training_validation_checkpoint_seconds"],
                   selection_wall_seconds=selected["elapsed_seconds"],new_fits=1,new_gradient_banks=0,
                   primary_request_sha256=receipt["attempts"][0]["request_sha256"],
                   accepted_request_sha256=receipt["request_sha256"],accepted_reply_sha256=receipt["reply_file_sha256"],
                   accepted_after_repair=len(receipt["attempts"])==2,test_truth_access_count=0)
    once(receipt_path(seed,index+1),summary)
    return summary


def fit_one(seed,index,stage,decision,receipt):
    check(0 <= index < END and decision.valid,"invalid fit request")
    if receipt_path(seed,index+1).is_file():
        from sol_state import source
        source(seed,index+1)
        return read(receipt_path(seed,index+1))
    orig.check_inputs()
    gpu = cuda.bind_cuda_before_runtime(1)
    check(gpu==GPU,"EIAS slot 1 differs from the qualified GPU")
    legacy = cuda.legacy_adapter()
    _,packages = legacy.frozen_inputs()
    task = prior.paths(GPFS,seed,333).task
    transport.admitted_device(task,packages,gpu,BRIDGE)
    locks = list((FORMAL/"physical_gpu_leases"/gpu).glob("physical-gpu-*.lock"))
    check(len(locks)==1 and locks[0].is_file(),"physical GPU lock missing or ambiguous")
    prepared = prepare(seed,trajectory(seed))
    with transport.physical_lease(locks[0],gpu):
        device = legacy.configure_device()
        cuda.verified_cuda_uuid(device,gpu)
        with legacy.cuda_adapter(device):
            return run(seed,index,stage,decision,receipt,prepared,packages)
