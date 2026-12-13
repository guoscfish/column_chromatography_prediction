"""Read-only history qualification and immutable Scientific Sol A7/M2 packets."""
from pathlib import Path
import os
from types import SimpleNamespace

import numpy as np

from research.lmabo_adaptive_acquisition_20261209 import scientific_short_window as transport
from research.scientific_ivr_complementarity_20261212 import revision_replay as prior
from stage_first import SEEDS, check, job_id, sha, stage_first

hist, orig, read, once = prior.hist, prior.orig, prior.read, prior.once
cuda = hist.cuda
ROOT = Path(os.environ["SOL"])
FORMAL = Path(os.environ["FORMAL"])
GPFS = Path(os.environ["GPFS"])
GPU = "GPU-ac1a4c81-6e5d-c41e-1394-218af25c9556"
BRIDGE = Path(os.environ["R"]) / "parity" / GPU / "hardware_parity.json"
ROUTE = "scientific-sol-pair-20261213-"+os.environ["DRAW"]
END = 1


def receipt_path(seed, target):
    return ROOT / "receipts" / f"seed_{seed}_L{333+target*32}.json"


def trajectory(seed):
    return ROOT / "rounds" / f"S-{seed}"


def source(seed, index):
    """Verify ordered prefix from the formal partition, without looking up labels."""
    p = prior.paths(GPFS,seed,333)
    part = orig.admission.formal_partition(seed)
    ids = part.sample_id.astype(str).to_numpy()
    labeled, pool, val = (part.loc[part.role.eq(role),"canonical_index"].to_numpy(int)
                          for role in ("l0","u0","validation"))
    historic = read(p.scientific.parent / "source.json")
    initial = prior.source_node(p.scientific,seed,0,hist.METHOD,ids,val,labeled,pool,transition=False)
    r0 = read(p.audit / "decision.json")["source"]
    check(initial["fit"]["checkpoint_sha256"] == historic["checkpoint_sha256"] == r0["start_checkpoint_sha256"]
          and sha(p.scientific / "fit_receipt.json") == r0["start_fit_sha256"]
          and initial["labeled_ids_hash"] == r0["ordered_L_sha256"]
          and initial["pool_ids_hash"] == r0["ordered_U_sha256"], "different Task D origin")
    route = trajectory(seed)
    node, fit = p.scientific, initial
    if index:
        anchor = read(route / "source.json")
        check(anchor["source_origin"] == ROUTE and anchor["source_receipt_sha256"] == r0["start_fit_sha256"]
              and all(anchor[k] == historic[k] for k in ("training","context_hash","target_scales","checkpoint_sha256")),
              "Sol state detached from admitted anchor")
        for t in range(index):
            node = route / f"round_{t:02d}"
            fit, selection, labeled, pool = prior.source_node(node,seed,t,hist.METHOD,ids,val,labeled,pool)
            receipt = read(receipt_path(seed,t+1))
            decision = read(node / "proposal_receipt.json")
            primary = ROOT / "outbox" / job_id(seed,t)
            check(sha(node/"proposal_receipt.json") == receipt["accepted_sha256"]
                  == sha(primary/"accepted_proposal.json")
                  and receipt["selection_sha256"] == sha(node/"selection_receipt.json")
                  and receipt["reveal_sha256"] == sha(node/"reveal_receipt.json")
                  and selection["outgoing_ids"] == decision["canonical_ids"]
                  and decision["valid"] and decision["route"]==ROUTE
                  and receipt["source_checkpoint_sha256"] == fit["fit"]["checkpoint_sha256"]
                  and receipt["ordered_batch_sha256"] == orig.stable_hash(selection["outgoing_ids"]),
                  "unverified selected batch")
            for j, attempt in enumerate(decision["attempts"]):
                folder = primary if j==0 else primary.with_name(primary.name+"-repair")
                check_reply(folder,attempt)
            node = route / f"round_{t+1:02d}"
            fit = prior.source_node(node,seed,t+1,hist.METHOD,ids,val,labeled,pool,transition=False)
            hist.v3.verify_files(node, fit["files"])
            check(receipt["fit_receipt_sha256"]==sha(node/"fit_receipt.json")
                  and receipt["checkpoint_sha256"]==fit["fit"]["checkpoint_sha256"]
                  and receipt["snapshot_sha256"]==sha(node/"llm_state.json")
                  and receipt["memory_sha256"]==sha(node/"memory.json")
                  and receipt["model"]==transport.MODEL and receipt["effort"]==transport.EFFORT
                  and receipt["seed"]==seed and receipt["round"]==t+1 and receipt["budget"]==fit["active_labels"]
                  and receipt["development"]==fit["validation"]
                  and receipt["physical_gpu_uuid"]==GPU and receipt["bridge_sha256"]==sha(BRIDGE)
                  and receipt["contract_sha256"] == sha(route/"contract.json")
                  and all(fit["fit"][k]==initial["fit"][k] for k in ("initialization_seed","initialization_hash"))
                  and fit["fit"]["test_labels_used_for_fit_or_checkpoint_selection"]==0
                  and fit["fit"]["validation_rows"]==len(val)==416 and fit["fit"]["train_rows"]==len(labeled),
                  "unsealed Sol fit or altered memory")
    context = SimpleNamespace(ids=lambda rows: ids[rows].tolist(),
                              preprocessing={"target_scales":historic["target_scales"]})
    state = SimpleNamespace(seed=seed,round=index,directory=node,context=context,labeled=labeled,pool=pool)
    return p, state, fit


def stage_request(seed,index):
    name = job_id(seed,index)
    p, state, fit = source(seed,index)
    path = ROOT / "outbox" / name / "request.json"
    frozen = read(state.directory / "llm_state.json")
    check(set(frozen["provenance"]["expected_observed"]) == set(state.context.ids(state.labeled))
          and [item["candidate_id"] for entry in frozen["history"] for item in entry["records"]]
          ==state.context.ids(state.labeled[333:]), "snapshot not bound to the ordered acquisitions")
    stage = orig._stage_state(state,p.data,fit)
    if index == 0:
        stage_first(seed,ROOT)
    if path.is_file():
        stage = hist.resume.bind_existing_stage(stage,read(path),name)
    request = dict(job_id=name,kind="formal",attempt=0,binding=stage.binding,messages=stage.messages)
    once(path,request)
    if index:
        previous = read(state.directory.parent/f"round_{index-1:02d}"/"proposal_receipt.json")
        once(path.with_name("ready.json"),dict(job_id=name,seed=seed,round=index,
             request_sha256=sha(path),checkpoint_sha256=stage.binding["checkpoint_sha256"],
             previous_request_sha256=previous["request_sha256"],
             previous_reply_file_sha256=previous["reply_file_sha256"],test_truth_access_count=0))
    return stage,path,request


def check_reply(folder, attempt):
    ident = attempt["model_identity"]
    check(attempt["job_id"]==folder.name and attempt["request_sha256"]==sha(folder/"request.json")
          and attempt["reply_file_sha256"]==sha(folder/"provider_reply.json")
          and attempt["model"]==ident["requested_model"]==ident["served_model"]==transport.MODEL
          and ident["reported_reasoning_effort"]==ident["requested_reasoning_effort"]==transport.EFFORT
          and ident["provider"]=="tremend" and attempt["wire_mode"]=="responses_stream"
          and attempt["key_slot"]=="key_01", "incorrect Sol/max provider facts or stale reply")


def receive(stage,path,job):
    """Use the original Sol/max physical checks, validator and one scoped repair."""
    primary = path
    attempts = []
    scope = decision = None
    for turn in range(2):
        check(not path.with_name("reconciled_provider_reply.json").exists(),
              "deliver only the single final provider_reply.json for this job")
        response, evidence, status = transport.bound_reply(path,job)
        if status:
            if turn and status=="WAITING_FOR_PROPOSAL":
                status = "WAITING_FOR_REPAIR"
            return None,None,status
        check_reply(path.parent,evidence)
        attempts.append(evidence)
        decision = hist.assess(stage,response["text"],prior=decision,scope=scope)
        if decision.valid:
            record = {**decision.receipt(),**evidence,"attempts":attempts,"route":ROUTE}
            once(primary.with_name("accepted_proposal.json"), record)
            return decision,record,"ACCEPTED"
        if not turn:
            scope,path,job = transport.repair_request(stage,path,job,decision,evidence)
    once(primary.with_name("scientific_rejection.json"), dict(errors=decision.errors,
         attempts=attempts,test_truth_access_count=0))
    return None,None,"SCIENTIFIC_REJECTED"
